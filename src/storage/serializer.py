"""Create a self-contained .vcomp from a Phase 3 spectrum, one member at a time."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from core.images import Source, integer
from core.svd_engine import Spectra
from .block_format import (ALGORITHMS, COLUMNS, INDEX, PACKED, VERSION as BLOCK_VERSION,
                           make_index, validate_index)
from .format import (ALGORITHM, ALPHA, FORMAT, MAX_FILE, MAX_META, VERSION,
                     check_array, factor_names, layout)


def write_atomic(path: str | Path, data: bytes) -> None:
    """Publish a complete file beside the temporary file, never replacing an existing path."""
    target = Path(path)
    temp = NamedTemporaryFile(dir=target.parent, prefix=".vcomp-", delete=False)
    try:
        with temp:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
        if os.name == "nt":
            os.rename(temp.name, target)  # Windows refuses an existing destination.
        else:
            os.link(temp.name, target)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def _manifest(source: Source, precision: str, version: int, algorithm: str, params: dict) -> dict:
    c, h, w = source.frame.channels.shape
    info = source.meta
    name = source.name.replace("\\", "/").split("/")[-1] or "image"
    original = {key: info[key] for key in ("width", "height", "mode", "file_bytes", "resized")}
    original.update(filename="".join(ch if ch.isprintable() else "_" for ch in name),
                    decoded_bytes=info["decoded_bytes"])
    return dict(format=FORMAT, version=version, application=FORMAT, source=original,
                created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                algorithm=algorithm, mode=source.frame.mode, width=w, height=h,
                channels=len(source.frame.mode), color_channels=c, pixel_bytes=source.frame.nbytes,
                precision=precision, params=params, arrays={})


def _write_array(archive: ZipFile, name: str, array: np.ndarray, field: tuple) -> dict:
    value = np.ascontiguousarray(array, dtype=field[1])
    check_array(name, value, field)
    buffer = BytesIO()
    np.save(buffer, value, allow_pickle=False)
    with buffer.getbuffer() as payload:
        archive.writestr(name, payload)
        return dict(shape=list(value.shape), dtype=value.dtype.name, nbytes=value.nbytes,
                    size_bytes=len(payload), sha256=sha256(payload).hexdigest())


def serialize_vcomp(source: Source, spec: Spectra, rank: int, precision: str = "float32",
                    *, path: str | Path | None = None) -> bytes:
    """Return finalized ZIP bytes, optionally publishing an exclusive copy on disk."""
    k = integer(rank, 1, spec.limit, "Retained rank")
    if spec.frame is not source.frame:
        raise ValueError("The spectrum must belong to the selected working image.")
    c, h, w = source.frame.channels.shape
    if len(spec.triples) != c:
        raise ValueError("Missing channel decomposition.")
    params = dict(solver=spec.method, cap=spec.limit, ranks=[k]*c,
                  matrix_shapes=[[h, w] for _ in range(c)])
    meta = _manifest(source, precision, VERSION, ALGORITHM, params)
    arrays = {}
    for i, (u, s, vt) in enumerate(spec.triples):
        arrays.update(zip(factor_names(i), (u[:, :k], s[:k], vt[:k]), strict=True))
    return _package(meta, arrays, source.frame.alpha, path)


def serialize_blocks(study, result, *, path: str | Path | None = None) -> bytes:
    """Export a measured uniform or adaptive result without another decomposition."""
    if not study.contains(result):
        raise ValueError("Select a result from the current block comparison.")
    return serialize_block_model(study.source, study.tiles, result.model, path=path)


def serialize_block_model(source, t, model, *, path=None) -> bytes:
    """Package one v3 allocation so a benchmark never charges for the other method."""
    if t.frame is not source.frame or model.meta["version"] != BLOCK_VERSION:
        raise ValueError("Use a current v3 block model for the selected source.")
    p = model.meta["params"].copy()
    p.pop("next_cost")
    p.update(grid_rows=t.shape[1], grid_cols=t.shape[2], columns=COLUMNS, solver="Exact")
    meta = _manifest(source, model.meta["precision"], BLOCK_VERSION,
                     ALGORITHMS[model.meta["algorithm"]], p)
    index = make_index(t,model.arrays["ranks"])
    packed = model.arrays["packed"]
    validate_index(meta, index, packed)
    return _package(meta, {INDEX:index, PACKED:packed}, t.frame.alpha, path)


def _package(meta: dict, arrays: dict, alpha: np.ndarray | None, path: str | Path | None) -> bytes:
    fields = layout(meta)
    if alpha is not None:
        arrays[ALPHA] = alpha
    if arrays.keys() != fields.keys():
        raise ValueError("Incomplete array inventory.")
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED, allowZip64=False) as archive:
        for name, view in arrays.items():
            meta["arrays"][name] = _write_array(archive, name, view, fields[name])
        manifest = json.dumps(meta, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
        if len(manifest) > MAX_META:
            raise ValueError("Manifest exceeds 64 KiB.")
        archive.writestr("metadata.json", manifest)
    data = output.getvalue()
    if len(data) > MAX_FILE:
        raise ValueError("File exceeds 64 MiB. Reduce the rank or dimensions.")
    if path is not None:
        write_atomic(path, data)
    return data
