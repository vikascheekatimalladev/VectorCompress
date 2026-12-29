"""Bounded, source-independent reader for VectorCompress SVD archives."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import struct
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile
import zlib

import numpy as np

from core.images import Frame, integer, pixels
from core.reconstruction import reconstruct_channels
from .block_format import INDEX, PACKED, VERSION as BLOCK_VERSION, validate_index
from .format import (ALPHA, MAX_DATA, MAX_ENTRIES, MAX_FILE, MAX_HEADER, MAX_META,
                     MAX_RATIO, check_array, factor_names, layout, require_keys)

Input = bytes | bytearray | str | Path


@dataclass(frozen=True)
class LoadedSVD:
    """Validated arrays indexed by their names in the manifest."""
    meta: dict
    arrays: dict[str, np.ndarray]

    def decode(self) -> Frame:
        return reconstruct_vcomp(self)


def bounded_bytes(raw: Input) -> bytes | bytearray:
    """Bound both the payload and ZIP directory before zipfile creates entry objects."""
    if not isinstance(raw, (bytes, bytearray)):
        with Path(raw).open("rb") as stream:
            raw = stream.read(MAX_FILE + 1)
    if len(raw) > MAX_FILE:
        raise ValueError("Archive exceeds 64 MiB.")
    if len(raw) < 22 or not raw.startswith(b"PK\x03\x04"):
        raise ValueError("Expected a complete .vcomp ZIP archive.")
    sig, disk, start, count, total, size, offset, comment = struct.unpack_from("<4s4H2LH", raw, len(raw)-22)
    if (sig != b"PK\x05\x06" or disk or start or count != total or comment
            or not 1 <= total <= MAX_ENTRIES or size > 8192 or offset + size != len(raw)-22
            or raw[-42:-38] == b"PK\x06\x07"):
        raise ValueError("Invalid ZIP directory, unsupported ZIP features or too many entries.")
    # Compare the actual number of directory records with the advertised total.
    cursor = offset
    for _ in range(total):
        if cursor+46 > len(raw)-22 or raw[cursor:cursor+4] != b"PK\x01\x02":
            raise ValueError("Invalid central directory record.")
        cursor += 46 + sum(struct.unpack_from("<3H", raw, cursor+28))
    if cursor != len(raw)-22:
        raise ValueError("ZIP directory count mismatch.")
    return raw


def read_member(archive: ZipFile, name: str) -> bytes:
    """Limit inflation even for a stream that lies about its expanded size."""
    size = archive.getinfo(name).file_size
    with archive.open(name, "r") as stream:
        data = stream.read(size + 1)
        if len(data) != size or stream.read(1):
            raise ValueError("Incorrect archive member length.")
    return data


def _check_entries(archive: ZipFile) -> None:
    entries = archive.infolist()
    if len(entries) > MAX_ENTRIES or len(set(archive.namelist())) != len(entries):
        raise ValueError("Too many or duplicate archive entries.")
    if sum(item.file_size for item in entries) > MAX_DATA + MAX_META + 10*MAX_HEADER:
        raise ValueError("Expanded archive exceeds the size limit.")
    for item in entries:
        name = item.filename
        if name != item.orig_filename or not re.fullmatch(
                r"metadata\.json|arrays/(?:alpha|blocks|packed|channel_[012]_(?:U|S|Vt))\.npy", name):
            raise ValueError("Unsafe path or unexpected archive member.")
        limit = MAX_META if name == "metadata.json" else MAX_DATA + MAX_HEADER
        if (not 0 < item.file_size <= limit or not 0 < item.compress_size <= MAX_FILE
                or item.file_size > MAX_RATIO*item.compress_size):
            raise ValueError("Invalid entry size or suspicious compression ratio.")
        if item.flag_bits & ~0x800 or item.compress_type != ZIP_DEFLATED:
            raise ValueError("Expected unencrypted ZIP_DEFLATED members.")
    if "metadata.json" not in archive.namelist():
        raise ValueError("Missing metadata.json manifest.")


def unique_object(pairs: list) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key in metadata.")
    return obj


def _descriptors(archive: ZipFile, meta: dict, fields: dict) -> None:
    """Validate the entire inventory and byte budget before reading any factor."""
    arrays = meta["arrays"]
    if (not isinstance(arrays, dict) or set(arrays) != set(fields)
            or set(archive.namelist()) != set(fields) | {"metadata.json"}):
        raise ValueError("Missing or unexpected arrays.")
    for name, (shape, dtype) in fields.items():
        desc = arrays[name]
        require_keys(desc, "shape dtype nbytes size_bytes sha256", name)
        n = math.prod(shape) * dtype.itemsize
        if (desc["shape"] != list(shape) or any(type(d) is not int for d in desc["shape"])
                or desc["dtype"] != dtype.name or type(desc["nbytes"]) is not int
                or desc["nbytes"] != n or not isinstance(desc["sha256"], str)
                or not re.fullmatch("[0-9a-f]{64}", desc["sha256"])):
            raise ValueError(f"Invalid array descriptor for {name}.")
        size = integer(desc["size_bytes"], n+1, n+MAX_HEADER, "Serialized array size")
        if archive.getinfo(name).file_size != size:
            raise ValueError(f"Inconsistent archive size for {name}.")


def _read_array(archive: ZipFile, name: str, field: tuple, desc: dict) -> np.ndarray:
    payload = read_member(archive, name)
    if len(payload) != desc["size_bytes"] or sha256(payload).hexdigest() != desc["sha256"]:
        raise ValueError(f"Checksum or length mismatch for {name}.")
    # Build the only allowed NPY v1 header from trusted geometry. An untrusted
    # dtype or shape never reaches NumPy's parser or allocation machinery.
    shape, dtype = field
    header = BytesIO()
    np.lib.format.write_array_header_1_0(header, dict(shape=shape, fortran_order=False, descr=dtype.str))
    if not payload.startswith(header.getvalue()) or len(payload) != header.tell() + desc["nbytes"]:
        raise ValueError(f"Incorrect shape, dtype or NPY header for {name}.")
    # The validated bytes own this read-only array. Do not parse or copy the payload twice.
    value = np.frombuffer(payload, dtype=dtype, offset=header.tell()).reshape(shape)
    check_array(name, value, field)
    return value


def read_svd(archive: ZipFile) -> LoadedSVD:
    """Read an already bounded archive. Used by the legacy compatibility entry point."""
    _check_entries(archive)
    try:
        meta = json.loads(read_member(archive, "metadata.json").decode("utf-8"), object_pairs_hook=unique_object)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Malformed UTF-8 JSON manifest.") from exc
    fields = layout(meta)
    _descriptors(archive, meta, fields)
    arrays = {}
    for name, field in fields.items():
        arrays[name] = _read_array(archive, name, field, meta["arrays"][name])
        if name == INDEX:
            validate_index(meta, arrays[INDEX])
        elif name == PACKED:
            validate_index(meta, arrays[INDEX], arrays[PACKED])
    return LoadedSVD(meta, arrays)


def load_vcomp(raw: Input) -> LoadedSVD:
    """Validate version 2 or 3 and return its manifest and factors, without rendering."""
    try:
        with ZipFile(BytesIO(bounded_bytes(raw))) as archive:
            return read_svd(archive)
    except (BadZipFile, OSError, RuntimeError, KeyError, IndexError, TypeError, struct.error,
            EOFError, OverflowError, zlib.error) as exc:
        raise ValueError("Cannot read this .vcomp file. The archive is damaged or unsupported.") from exc


def reconstruct_vcomp(model: LoadedSVD) -> Frame:
    """Use the Phase 2 product, rounding and clipping, preserving the raw alpha plane."""
    if model.meta["version"] == BLOCK_VERSION:
        from core.adaptive_reconstruction import reconstruct_blocks
        m = model.meta
        p = m["params"]
        shape = (m["color_channels"],m["height"],m["width"])
        ranks = model.arrays[INDEX][:,7].reshape(shape[0],p["grid_rows"],p["grid_cols"])
        values, _ = reconstruct_blocks(shape, p["tile_h"], p["tile_w"], ranks, model.arrays[PACKED])
        return pixels(values,model.arrays.get(ALPHA))
    triples = [tuple(model.arrays[key] for key in factor_names(i))
               for i in range(model.meta["color_channels"])]
    return pixels(reconstruct_channels(triples), model.arrays.get(ALPHA))


def decode_vcomp(raw: Input) -> Frame:
    """Return a uint8 Frame using only the archive bytes or path."""
    return load_vcomp(raw).decode()
