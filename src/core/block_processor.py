"""Deterministic spatial blocks shared by fitting, inspection and decoding."""
from dataclasses import dataclass

import numpy as np

from .images import Frame, MAX_SIDE, MAX_WORK, integer

MAX_TILES = 12288


@dataclass(frozen=True, slots=True)
class Block:
    """Spatial index repeats for each channel. Coordinates are zero-based pixels."""
    index: int
    channel: int
    row: int
    col: int
    height: int
    width: int

    @property
    def region(self) -> tuple[int, slice, slice]:
        return (self.channel, slice(self.row, self.row+self.height),
                slice(self.col, self.col+self.width))

    @property
    def location(self) -> tuple[int, int, int, int, int]:
        return self.channel, self.row, self.col, self.height, self.width


def partition(channels: int, height: int, width: int, tile_h: int,
              tile_w: int) -> tuple[int, int, list[Block]]:
    """Channel-major, then row-major. Clip each cell to its true extent."""
    c = integer(channels, 1, 3, "Channels")
    h = integer(height, 1, MAX_SIDE, "Height")
    w = integer(width, 1, MAX_SIDE, "Width")
    th = integer(tile_h, 1, 128, "Block height")
    tw = integer(tile_w, 1, 128, "Block width")
    if c == 2 or h*w > MAX_WORK:
        raise ValueError("Expected a working grayscale or RGB image of at most 3 MP.")
    ny, nx = (h+th-1)//th, (w+tw-1)//tw
    if c*ny*nx > MAX_TILES:
        raise ValueError("Too many channel blocks. Increase the block size or resize the image.")
    blocks = [Block(iy*nx+ix, ch, y, x, min(th, h-y), min(tw, w-x))
              for ch in range(c) for iy, y in enumerate(range(0, h, th))
              for ix, x in enumerate(range(0, w, tw))]
    return ny, nx, blocks


def block_sizes(frame: Frame) -> list[int]:
    """Offer meaningful grid sizes, including a single cell for tiny inputs."""
    c, h, w = frame.channels.shape
    sizes = [s for s in (8, 16, 32, 64, 128)
             if s <= max(h, w) and c*((h+s-1)//s)*((w+s-1)//s) <= MAX_TILES]
    return sizes or [max(h, w)]


def block_view(frame: Frame, block: Block) -> np.ndarray:
    """Return a read-only channel slice without copying pixels."""
    view = frame.channels[block.region]
    if view.shape != (block.height, block.width):
        raise ValueError("Block is outside the working image.")
    view.setflags(write=False)
    return view
