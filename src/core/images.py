"""Read-only image ingestion and explicit working-copy transformations."""
from dataclasses import dataclass
from io import BytesIO
import warnings
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_INPUT = 32 * 1024**2
MAX_PIXELS = 16_000_000
MAX_SIDE = 2048
MAX_WORK = 3_000_000


def integer(x, lo: int, hi: int, label: str) -> int:
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or not lo <= x <= hi:
        raise ValueError(f"{label} must be an integer from {lo} to {hi}.")
    return int(x)


@dataclass(frozen=True)
class Frame:
    pixels: np.ndarray
    alpha: np.ndarray | None = None

    def __post_init__(self):
        a = self.pixels
        if a.dtype != np.uint8 or not (a.ndim == 2 or (a.ndim == 3 and a.shape[2] == 3)):
            raise ValueError("Expected an 8-bit grayscale or RGB array.")
        h, w = a.shape[:2]
        if min(h, w) < 1 or max(h, w) > MAX_SIDE or h*w > MAX_WORK:
            raise ValueError("Working image too large. Resize to ≤2048 per side and ≤3 MP.")
        if self.alpha is not None and (self.alpha.shape != (h, w) or self.alpha.dtype != np.uint8):
            raise ValueError("Alpha dimensions or type do not match.")

    @property
    def mode(self):
        return ("L" if self.pixels.ndim == 2 else "RGB") + ("A" if self.alpha is not None else "")

    @property
    def channels(self):
        return self.pixels[None] if self.pixels.ndim == 2 else self.pixels.transpose(2, 0, 1)

    @property
    def nbytes(self):
        return self.pixels.nbytes + (0 if self.alpha is None else self.alpha.nbytes)

    def image(self) -> Image.Image:
        im = Image.fromarray(self.pixels)
        if self.alpha is not None:
            im.putalpha(Image.fromarray(self.alpha))
        return im

    def png(self) -> bytes:
        return png_bytes(self.image())


def png_bytes(image: Image.Image) -> bytes:
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


@dataclass(frozen=True)
class Source:
    frame: Frame
    name: str
    meta: dict


def read_image(data: bytes, name="image", mode="Auto", max_side=None, *, timings=None) -> Source:
    """Orient before optional thumbnailing. Never write to the source."""
    start = perf_counter()
    if not data or len(data) > MAX_INPUT:
        raise ValueError("Choose a non-empty image up to 32 MiB.")
    if mode not in ("Auto", "RGB", "Grayscale"):
        raise ValueError("Unknown colour mode.")
    if max_side is not None:
        integer(max_side, 1, MAX_SIDE, "Longest side")
    try:
        with warnings.catch_warnings(), Image.open(BytesIO(data), formats=["JPEG","PNG","WEBP"]) as im:
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            if im.width*im.height > MAX_PIXELS or max(im.size) > 16384:
                raise ValueError("Input exceeds 16 MP or 16384 pixels on one side.")
            if getattr(im, "is_animated", False):
                raise ValueError("Select a still image. Animated files are unsupported.")
            w, h = im.size
            meta = dict(format=im.format, file_bytes=len(data), width=w, height=h,
                        mode=im.mode, channels=len(im.getbands()), exif_orientation=im.getexif().get(274, 1))
            # NumPy sample storage before orientation, conversion and resizing.
            sample_bytes = 2 if im.mode.startswith("I;16") else 4 if im.mode in ("I", "F") else 1
            meta["decoded_bytes"] = w * h * meta["channels"] * sample_bytes
            alpha = "A" in im.getbands() or "transparency" in im.info
            grey = mode == "Grayscale" or (mode == "Auto" and im.mode in ("1","L","LA","I","I;16"))
            if max_side is None and (max(w,h) > MAX_SIDE or w*h > MAX_WORK):
                raise ValueError("Choose an explicit resize limit for this large image.")
            im.load()
            decoded = perf_counter()
            oriented = ImageOps.exif_transpose(im)
            target = ("L" if grey else "RGB") + ("A" if alpha else "")
            if im.mode in ("I;16","I;16B","I;16L","I"):
                oriented = Image.fromarray(np.rint(np.clip(np.asarray(oriented,dtype=float),0,65535)/257).astype("uint8"))
            work = oriented.convert(target)
            if max_side:
                work.thumbnail((max_side,max_side), Image.Resampling.LANCZOS)
            a = np.array(work)
            mask = a[..., -1].copy() if alpha else None
            x = (a[..., 0] if grey else a[..., :3]).copy() if alpha else a
            frame = Frame(x, mask)
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError,
            Image.DecompressionBombWarning, SyntaxError, EOFError, OverflowError) as e:
        raise ValueError("Cannot decode this file. Use a valid JPEG, PNG or WebP image.") from e
    meta.update(working_shape=list(x.shape), working_mode=frame.mode, working_bytes=frame.nbytes,
                resized=work.size != oriented.size, max_side=max_side)
    if timings is not None:
        timings.update(decode_ms=1000*(decoded-start), preprocess_ms=1000*(perf_counter()-decoded))
    return Source(frame, str(name)[:150], meta)


def pixels(channels: np.ndarray, alpha=None) -> Frame:
    if not np.isfinite(channels).all():
        raise ValueError("Reconstruction produced non-finite values.")
    a = channels[0] if len(channels) == 1 else np.moveaxis(channels, 0, 2)
    return Frame(np.clip(np.rint(a), 0, 255).astype(np.uint8), alpha)


def demo() -> bytes:
    """A reproducible test scene with smooth sky, ridges, reflections and fine detail."""
    from PIL import ImageDraw
    w, h = 640, 416
    y, x = np.indices((h,w))
    stops = [0,95,220,259,260,415]
    colors = np.array([[27,62,91],[94,150,168],[255,202,152],[251,169,125],[104,169,173],[13,65,81]])
    canvas = np.stack([np.interp(y,stops,c) for c in colors.T], axis=2)
    rng = np.random.default_rng(18)
    water = y >= 260
    canvas[water] += rng.normal(0,5,(h,w))[water,None]
    im = Image.fromarray(np.clip(canvas,0,255).astype("uint8"))
    d = ImageDraw.Draw(im)
    d.ellipse((405,75,505,175), fill="#ffecb7")
    for i,c in enumerate(["#73869a","#53697c","#254c5e","#143947"]):
        xs=np.arange(-8,w+12,8)
        ys=155+i*30+32*np.sin(xs/76+i*1.9)+17*np.cos(xs/35+i)+rng.normal(0,4,len(xs))
        d.polygon([(0,260),*zip(xs.tolist(),ys.astype(int).clip(0,260).tolist()),(w,260)],fill=c)
    for j in range(520):
        xx=int(rng.normal(451,34)) if j%2 else int(rng.integers(w))
        yy=int(rng.integers(261,h))
        d.line((xx,yy,xx+int(rng.integers(2,26)),yy),fill="#ffdc99" if j%2 else "#34707a")
    for xx in range(0,178,4):
        base=360-xx//3
        height=int(rng.uniform(.45,1)*(210-xx))
        for b in range(9):
            a=xx
            t=base-height+int(height*.08*b)
            r=int(height*(.055+.012*b))
            d.polygon([(a,t),(a-r,t+height//4),(a+r,t+height//4)],fill="#0a2936")
        d.line((xx,base-height,xx,base),fill="#0a2936",width=2)
    d.polygon([(0,330),(180,294),(298,370),(439,416),(0,416)],fill="#0a2936")
    return png_bytes(im)
