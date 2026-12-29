"""Non-overlapping channel-first image patches and their reversible layout."""
from dataclasses import dataclass

import numpy as np

from .images import Frame, MAX_SIDE, MAX_WORK, integer, pixels

MAX_PATCH_VALUES = 6_500_000
MAX_PATCHES = 65_536


@dataclass(frozen=True, slots=True)
class Patch:
    index: int
    row: int
    column: int
    height: int
    width: int


@dataclass(frozen=True)
class PatchGrid:
    channels: int
    height: int
    width: int
    side: int

    def __post_init__(self):
        integer(self.channels,1,3,"Colour channels")
        integer(self.height,1,MAX_SIDE,"Height")
        integer(self.width,1,MAX_SIDE,"Width")
        integer(self.side,1,32,"Patch side")
        if self.channels == 2 or self.height*self.width > MAX_WORK:
            raise ValueError("Expected one or three channels within the working image limits.")
        if self.count > MAX_PATCHES or self.count*self.features > MAX_PATCH_VALUES:
            raise ValueError("Patch matrix exceeds 65,536 rows or 6,500,000 entries. "
                             "Change patch size or explicitly resize the working copy.")

    @property
    def rows(self) -> int:
        return (self.height+self.side-1)//self.side

    @property
    def columns(self) -> int:
        return (self.width+self.side-1)//self.side

    @property
    def count(self) -> int:
        return self.rows*self.columns

    @property
    def features(self) -> int:
        return self.channels*self.side**2

    @property
    def bound(self) -> int:
        return min(self.count-1,self.features)

    def location(self, index: int) -> Patch:
        """Recover the original, unpadded extent of any row in the feature matrix."""
        i = integer(index,0,self.count-1,"Patch index")
        y, x = divmod(i,self.columns)
        y, x = y*self.side, x*self.side
        return Patch(i,y,x,min(self.side,self.height-y),min(self.side,self.width-x))

    def channels_from_rows(self, rows: np.ndarray) -> np.ndarray:
        """Invert the reshape and crop the right and bottom padding."""
        a = np.asarray(rows)
        if (a.shape != (self.count,self.features) or a.dtype.kind not in "iuf"
                or not np.isfinite(a).all()):
            raise ValueError("Expected a finite patch matrix matching the original geometry.")
        c,ny,nx,s = self.channels,self.rows,self.columns,self.side
        data = a.reshape(ny,nx,c,s,s).transpose(2,0,3,1,4).reshape(c,ny*s,nx*s)
        return data[:,:self.height,:self.width]


@dataclass(frozen=True)
class PatchDataset:
    matrix: np.ndarray
    grid: PatchGrid
    alpha: np.ndarray | None
    padding: str

    def reassemble(self, rows: np.ndarray) -> Frame:
        """Round and clip reconstructed features, restoring the separate original alpha."""
        return pixels(self.grid.channels_from_rows(rows),self.alpha)


def patch_sizes(frame: Frame) -> list[int]:
    """Show only feasible sizes that yield at least two observations."""
    choices = []
    for side in (2,4,8,16,32):
        try:
            grid = PatchGrid(*frame.channels.shape,side)
        except ValueError:
            continue
        if grid.count >= 2:
            choices.append(side)
    if not choices and 1 < frame.pixels.shape[0]*frame.pixels.shape[1] <= MAX_PATCHES:
        return [1]
    return choices


def extract_patches(frame: Frame, side: int = 8, *, padding: str = "reflect") -> PatchDataset:
    """Return row-major observations. Each RGB row includes all three colour planes."""
    if padding not in ("reflect","edge"):
        raise ValueError("Choose reflection or edge padding.")
    grid = PatchGrid(*frame.channels.shape,side)
    c,ny,nx = grid.channels,grid.rows,grid.columns
    values = frame.channels
    for axis, size, padded in ((1,grid.height,ny*side),(2,grid.width,nx*side)):
        if padded > size:
            pad = [(0,0)]*3
            pad[axis] = (0,padded-size)
            values = np.pad(values,pad,mode="edge" if size == 1 else padding)
    rows = values.reshape(c,ny,side,nx,side).transpose(1,3,0,2,4).reshape(grid.count,grid.features)
    rows = np.ascontiguousarray(rows).view()
    rows.setflags(write=False)
    return PatchDataset(rows,grid,frame.alpha,padding)
