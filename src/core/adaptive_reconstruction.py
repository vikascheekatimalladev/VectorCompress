"""Validate and reconstruct channel-major streams of compact block factors."""
from collections.abc import Sequence
import numpy as np

from .block_processor import Block, partition
from .images import integer
from .reconstruction import reconstruct


def validate_stream(blocks: Sequence[Block], ranks: np.ndarray, packed: np.ndarray,
                    *, minimum: int = 0, maximum: int = 128) -> None:
    """Reject missing, truncated, non-finite and out-of-order block data."""
    if (ranks.size != len(blocks) or ranks.dtype.kind not in "ui" or packed.ndim != 1
            or packed.dtype.kind != "f" or not np.isfinite(packed).all()):
        raise ValueError("Invalid block ranks or numerical stream.")
    offset = 0
    for block, rank in zip(blocks, ranks.flat, strict=True):
        h, w = block.height, block.width
        k = integer(rank, min(minimum,h,w), min(maximum,h,w), "Block rank")
        if k:
            start = offset + h*k
            s = packed[start:start+k]
            if len(s) != k or np.any(s < 0) or np.any(s[1:] > s[:-1]):
                raise ValueError("Invalid singular spectrum in block stream.")
            offset += (h+w+1)*k
    if offset != packed.size:
        raise ValueError("Block ranks disagree with the packed factor length.")


def reconstruct_blocks(shape: tuple[int, int, int], tile_h: int, tile_w: int,
                       ranks: np.ndarray, packed: np.ndarray, *,
                       measure: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Use canonical coordinates and optional reference samples for pre-rounding SSE."""
    ny, nx, blocks = partition(*shape, tile_h, tile_w)
    if ranks.shape != (shape[0], ny, nx):
        raise ValueError("Block rank grid does not match the image.")
    validate_stream(blocks, ranks, packed)
    if measure is not None and measure.shape != shape:
        raise ValueError("Incompatible comparison image.")
    error = np.empty(len(blocks), dtype=np.float64) if measure is not None else None
    result = np.zeros(shape, dtype=packed.dtype)
    offset = 0
    for i, (block, rank) in enumerate(zip(blocks, ranks.flat, strict=True)):
        k = int(rank)
        h, w = block.height, block.width
        if k:
            start = offset + h*k
            end = start + k
            u = packed[offset:start].reshape(h,k)
            s = packed[start:end]
            vt = packed[end:end+k*w].reshape(k,w)
            result[block.region] = reconstruct((u,s,vt))
            offset = end + k*w
        if measure is not None:
            diff = result[block.region].astype(np.float64) - measure[block.region]
            error[i] = np.einsum("ij,ij->", diff, diff)
    return result, error
