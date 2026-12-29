"""Shared constraints for the version 2 and 3 SVD wire formats."""
from datetime import datetime
import math

import numpy as np

from core.images import MAX_INPUT, MAX_PIXELS, MAX_SIDE, MAX_WORK, integer
from core.svd_engine import dtype_of

FORMAT = "VectorCompress"
VERSION = 2
ALGORITHM = "svd_truncated"
MAX_FILE = 64 * 1024**2
MAX_DATA = 56 * 1024**2
MAX_META = 65536
MAX_HEADER = 1024
MAX_ENTRIES = 11
MAX_RATIO = 1100  # Allow DEFLATE's long runs of zero-valued factors.
ALPHA = "arrays/alpha.npy"
Fields = dict[str, tuple[tuple[int, ...], np.dtype]]
# Decoded bytes per sample location for the still-image modes accepted by Phase 1.
_SOURCE_STRIDE = {"1": 1, "L": 1, "P": 1, "LA": 2, "PA": 2, "I;16": 2, "I;16B": 2,
                  "I;16L": 2, "I;16N": 2, "RGB": 3, "YCbCr": 3, "RGBA": 4, "CMYK": 4,
                  "I": 4, "F": 4, "RGBX": 4}


def factor_names(channel: int) -> tuple[str, str, str]:
    prefix = f"arrays/channel_{channel}_"
    return prefix + "U.npy", prefix + "S.npy", prefix + "Vt.npy"


def require_keys(value: dict, keys: str, label: str) -> None:
    if not isinstance(value, dict) or set(value) != set(keys.split()):
        raise ValueError(f"Missing or unexpected fields in {label}.")


def _check_source(source: dict) -> None:
    require_keys(source, "filename width height mode file_bytes decoded_bytes resized", "source")
    name = source["filename"]
    if (not isinstance(name, str) or not 1 <= len(name) <= 150 or not name.isprintable()
            or "/" in name or "\\" in name):
        raise ValueError("Invalid source filename.")
    w = integer(source["width"], 1, 16384, "Source width")
    h = integer(source["height"], 1, 16384, "Source height")
    integer(source["file_bytes"], 1, MAX_INPUT, "Upload bytes")
    mode = source["mode"]
    if (w*h > MAX_PIXELS or type(source["resized"]) is not bool
            or not isinstance(mode, str) or mode not in _SOURCE_STRIDE):
        raise ValueError("Invalid source image description.")
    size = integer(source["decoded_bytes"], 1, MAX_PIXELS * 4, "Source pixel bytes")
    if size != w*h*_SOURCE_STRIDE[mode]:
        raise ValueError("Inconsistent source pixel size.")


def layout(meta: dict) -> Fields:
    """Derive every allowed member from bounded geometry, never from NPY headers."""
    require_keys(meta, "format version application source created_utc algorithm mode width height "
                 "channels color_channels pixel_bytes precision params arrays", "manifest")
    if meta["format"] != FORMAT or meta["application"] != FORMAT:
        raise ValueError("Unrecognized VectorCompress format.")
    from .block_format import VERSION as BLOCK_VERSION, ALGORITHMS, block_fields
    if type(meta["version"]) is not int or meta["version"] not in (VERSION, BLOCK_VERSION):
        raise ValueError("Unsupported VectorCompress version.")
    algorithms = (ALGORITHM,) if meta["version"] == VERSION else tuple(ALGORITHMS.values())
    if meta["algorithm"] not in algorithms:
        raise ValueError("Unsupported compression algorithm.")
    _check_source(meta["source"])
    try:
        datetime.strptime(meta["created_utc"], "%Y-%m-%dT%H:%M:%SZ")
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid UTC creation time.") from exc
    mode = meta["mode"]
    if mode not in ("L", "LA", "RGB", "RGBA"):
        raise ValueError("Unsupported reconstruction mode.")
    h = integer(meta["height"], 1, MAX_SIDE, "Height")
    w = integer(meta["width"], 1, MAX_SIDE, "Width")
    c = integer(meta["color_channels"], 1, 3, "SVD channels")
    if (h*w > MAX_WORK or c != (1 if mode.startswith("L") else 3)
            or integer(meta["channels"], 1, 4, "Channels") != len(mode)
            or integer(meta["pixel_bytes"], 1, MAX_WORK*4, "Pixel bytes") != len(mode)*h*w):
        raise ValueError("Inconsistent dimensions or channel configuration.")
    src = meta["source"]
    working = sorted((w, h))
    original = sorted((src["width"], src["height"]))
    if (src["resized"] != (working != original)
            or any(a > b for a, b in zip(working, original))):
        raise ValueError("Image dimensions disagree with the source.")
    dtype = dtype_of(meta["precision"]).newbyteorder("<")
    if meta["version"] == BLOCK_VERSION:
        fields = block_fields(meta, dtype)
    else:
        fields = _svd_fields(meta, h, w, c, dtype)
    if mode.endswith("A"):
        fields[ALPHA] = ((h, w), np.dtype("uint8"))
    if sum(math.prod(shape)*dt.itemsize for shape, dt in fields.values()) > MAX_DATA:
        raise ValueError("Model exceeds 56 MiB. Reduce the rank, precision or image dimensions.")
    return fields


def _svd_fields(meta: dict, h: int, w: int, c: int, dtype: np.dtype) -> Fields:
    params = meta["params"]
    require_keys(params, "solver cap ranks matrix_shapes", "compression parameters")
    if params["solver"] not in ("Exact", "Randomized"):
        raise ValueError("Unknown decomposition method.")
    cap = integer(params["cap"], 1, min(h, w), "SVD cap")
    ranks, shapes = params["ranks"], params["matrix_shapes"]
    if not isinstance(ranks, list) or len(ranks) != c or shapes != [[h, w]] * c:
        raise ValueError("Inconsistent channel ranks or matrix shapes.")
    fields = {}
    for i, rank in enumerate(ranks):
        k = integer(rank, 1, cap, "Retained rank")
        if any(type(x) is not int for x in shapes[i]):
            raise ValueError("Matrix dimensions must be integers.")
        u, s, vt = factor_names(i)
        fields[u], fields[s], fields[vt] = ((h, k), dtype), ((k,), dtype), ((k, w), dtype)
    return fields


def check_array(name: str, array: np.ndarray, field: tuple) -> None:
    """Apply the same numerical checks before writing and after reading."""
    if (array.shape, array.dtype) != field or array.dtype.hasobject:
        raise ValueError(f"Wrong shape or precision for {name}.")
    if name == ALPHA:
        return
    if not np.isfinite(array).all() or np.max(np.abs(array), initial=0) > 1e8:
        raise ValueError(f"Non-finite or out-of-range values in {name}.")
    if name.endswith("_S.npy") and (np.any(array < 0) or np.any(array[:-1] < array[1:])):
        raise ValueError("Expected nonnegative, descending singular values.")
