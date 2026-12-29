"""VCOMP 3 grid schema. The index is a single checked uint32 matrix."""
import numpy as np

from core.adaptive_reconstruction import validate_stream
from core.block_processor import partition
from core.images import integer
from .format import MAX_DATA, require_keys

VERSION = 3
ALGORITHMS = {"adaptive": "adaptive_block_svd", "uniform": "uniform_block_svd"}
INDEX = "arrays/blocks.npy"
PACKED = "arrays/packed.npy"
COLUMNS = ["channel", "block", "row", "column", "height", "width", "available", "rank", "offset"]


def block_fields(meta: dict, dtype: np.dtype) -> dict:
    """Derive index size from the working geometry before accepting any payload."""
    p = meta["params"]
    require_keys(p, "tile_h tile_w grid_rows grid_cols minimum maximum order values "
                 "target_bytes budget_bytes common_rank columns solver", "block parameters")
    c, h, w = meta["color_channels"], meta["height"], meta["width"]
    ny, nx, blocks = partition(c,h,w,p["tile_h"],p["tile_w"])
    high = integer(p["maximum"],1,min(p["tile_h"],p["tile_w"]),"Maximum rank")
    integer(p["minimum"],0,high,"Minimum rank")
    if (integer(p["grid_rows"],1,h,"Grid rows") != ny or
            integer(p["grid_cols"],1,w,"Grid columns") != nx or
            p["columns"] != COLUMNS or p["order"] != "channel,row,column" or p["solver"] != "Exact"):
        raise ValueError("Invalid block grid, index schema or solver.")
    if meta["algorithm"] == ALGORITHMS["uniform"]:
        integer(p["common_rank"],0,high,"Common rank")
    elif p["common_rank"] is not None:
        raise ValueError("An adaptive stream cannot specify a common rank.")
    alpha = h*w if meta["mode"].endswith("A") else 0
    total = integer(p["target_bytes"],alpha,MAX_DATA,"Total budget")
    budget = integer(p["budget_bytes"],0,MAX_DATA,"Factor budget")
    if total != budget + alpha:
        raise ValueError("The factor budget must reserve all alpha bytes.")
    count = integer(p["values"],0,budget//dtype.itemsize,"Packed value count")
    if count > sum((b.height+b.width+1)*min(high,b.height,b.width) for b in blocks):
        raise ValueError("Too many factor values for this grid.")
    return {INDEX: ((len(blocks),len(COLUMNS)),np.dtype("<u4")), PACKED: ((count,),dtype)}


def make_index(tiles, ranks: np.ndarray) -> np.ndarray:
    """Encode offsets in scalars, in U, s, Vt order, without per-block ZIP entries."""
    table = np.empty((len(tiles.blocks),len(COLUMNS)), dtype="<u4")
    offset = 0
    for i, (block, rank) in enumerate(zip(tiles.blocks, ranks.flat, strict=True)):
        table[i] = (block.channel,block.index,block.row,block.col,block.height,block.width,
                    tiles.available[i],rank,offset)
        offset += int(rank)*(block.height+block.width+1)
    return table


def validate_index(meta: dict, table: np.ndarray, packed: np.ndarray | None = None) -> None:
    """Match every position, clipped shape, prefix, offset and total to the canonical grid."""
    p = meta["params"]
    _, _, blocks = partition(meta["color_channels"],meta["height"],meta["width"],p["tile_h"],p["tile_w"])
    if table.shape != (len(blocks),len(COLUMNS)) or table.dtype != np.dtype("<u4"):
        raise ValueError("Invalid block index.")
    offset = 0
    for b, row in zip(blocks,table,strict=True):
        ch, index, y, x, h, w, available, k, start = map(int,row)
        if (ch,index,y,x,h,w) != (b.channel,b.index,b.row,b.col,b.height,b.width) or start != offset:
            raise ValueError("Invalid coordinates, edge dimensions or packed offset.")
        integer(available,0,min(h,w),"Available rank")
        integer(k,min(available,p["minimum"]),min(available,p["maximum"]),"Block rank")
        if p["common_rank"] is not None and k != min(p["common_rank"],available):
            raise ValueError("Ranks violate the declared uniform baseline.")
        offset += k*(h+w+1)
    if offset != p["values"]:
        raise ValueError("Block ranks and packed value count disagree.")
    if packed is not None:
        validate_stream(blocks,table[:,7],packed,maximum=p["maximum"])
