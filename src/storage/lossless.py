"""VectorCompress v4. Integer SVD prediction + reversible prediction of residuals.

A compact, quantized rank-one prediction is replayed identically across BLAS
implementations. Errors are stored in Z/256Z. Neither a source file nor a
second image is required to recover all oriented 8-bit samples.
"""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image, ImageOps

from core.images import MAX_INPUT, MAX_PIXELS, integer, png_bytes
from .decoder import read_member, unique_object
from .format import MAX_FILE, require_keys

FACTORS = "factors.i16"
ERRORS = "residual.bin"
MANIFEST = "metadata.json"
ALGORITHM = "svd_residual"
MODES = ("L", "LA", "RGB", "RGBA")


def source_pixels(raw):
    if not 0 < len(raw) <= MAX_INPUT:
        raise ValueError("Choose an image up to 32 MB.")
    if raw.startswith(b"\x89PNG\r\n\x1a\n") and raw[24:25] == b"\x10":
        raise ValueError("Lossless mode requires an 8-bit image. This PNG uses 16-bit samples.")
    with Image.open(BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as im:
        if max(im.size) > 16384 or im.width * im.height > MAX_PIXELS:
            raise ValueError("Choose an image up to 16 megapixels and 16,384 pixels per side.")
        if getattr(im, "is_animated", False) or im.mode not in (*MODES, "1", "P"):
            raise ValueError("Choose a still 8-bit RGB or grayscale picture for lossless compression.")
        im.load()
        alpha = "A" in im.mode or "transparency" in im.info
        mode = ("L" if im.mode in ("1", "L", "LA") else "RGB") + ("A" if alpha else "")
        pic = ImageOps.exif_transpose(im).convert(mode)
        return np.asarray(pic).reshape(pic.height, pic.width, len(mode)), mode


def _fit(plane):
    """Compute a dominant singular triplet in a small randomized subspace."""
    a = plane.astype(np.float32)
    h, w = a.shape
    if min(h,w) <= 5:
        u, s, vt = np.linalg.svd(a, full_matrices=False)
        left = u[:,0]
    else:
        omega = np.random.default_rng(23).standard_normal((w,5),dtype=np.float32)
        q = np.linalg.qr(a @ omega, mode="reduced")[0]
        q = np.linalg.qr(a @ (a.T @ q), mode="reduced")[0]
        u, s, vt = np.linalg.svd(q.T @ a, full_matrices=False)
        left = q @ u[:,0]
    scale = max(float(np.max(np.abs(left))),1e-12)
    # Q12 and Q5. Their outer product fits signed 32-bit arithmetic.
    x = np.rint(left*(4096/scale)).clip(-4096,4096)
    y = np.rint(vt[0]*(s[0]*scale*32)).clip(-32768,32767)
    return np.concatenate([x,y]).astype("<i2")


def _predict(factors,h):
    left = factors[:h].astype(np.int32)
    right = factors[h:].astype(np.int32)
    product = np.multiply.outer(left,right)
    product += 65536
    product >>= 17
    return product.astype(np.uint8)


def _filter(residual):
    # Pick one of four invertible difference filters per plane by sampling
    # how small the resulting signed byte deltas are on a grid.
    def score(a):
        sample=a[::max(1,a.shape[0]//512),::max(1,a.shape[1]//512)]
        return np.abs(sample.view(np.int8).astype(np.int16)).sum()
    def diff(a,axis):
        out=a.copy()
        if axis==1:
            out[:,1:] -= a[:,:-1]
        else:
            out[1:] -= a[:-1]
        return out
    dx=diff(residual,1)
    dy=diff(residual,0)
    mixed=diff(dx,0)
    candidates=(residual,dx,dy,mixed)
    i=min(range(4),key=lambda i:score(candidates[i]))
    return bytes([i])+candidates[i].tobytes()


def _checksum(pixels,mode):
    h,w,_=pixels.shape
    digest=sha256(f"VC4/{mode}/{w}/{h}/".encode())
    digest.update(np.ascontiguousarray(pixels))
    return digest.hexdigest()


def encode(raw):
    return encode_pixels(*source_pixels(raw))


def encode_pixels(pixels, mode):
    h,w,c=pixels.shape
    if (mode not in MODES or c!=len(mode) or pixels.dtype!=np.uint8 or
            min(h,w)<1 or max(h,w)>16384 or h*w>MAX_PIXELS):
        raise ValueError("Unsupported image dimensions or sample format.")
    factors,errors=bytearray(),bytearray()
    for i in range(c):
        # Reversible colour decorrelation: R-G, G, B-G and optional alpha.
        plane=pixels[:,:,i].astype(np.int16)
        if c>=3 and i in (0,2):
            plane-=pixels[:,:,1]
        pair=_fit(plane)
        prediction=_predict(pair,h)
        residual=plane.astype(np.uint8)-prediction
        factors.extend(pair.tobytes())
        errors.extend(_filter(residual))
    meta=dict(format="VectorCompress",version=4,algorithm=ALGORITHM,width=w,height=h,
              mode=mode,params={"rank":1},precision="Q12/Q5",sha256=_checksum(pixels,mode))
    buf=BytesIO()
    with ZipFile(buf,"w",compression=ZIP_DEFLATED,compresslevel=6,allowZip64=False) as z:
        z.writestr(MANIFEST,json.dumps(meta,separators=(",",":")))
        z.writestr(FACTORS,factors)
        z.writestr(ERRORS,errors)
    if buf.tell()>MAX_FILE:
        raise ValueError("This image exceeds the 64 MB archive limit.")
    return buf.getvalue()


@dataclass
class Restored:
    samples: np.ndarray
    mode: str

    def image(self):
        return Image.fromarray(self.samples[:,:,0] if self.mode=="L" else self.samples)

    def png(self):
        return png_bytes(self.image())


@dataclass
class LosslessModel:
    meta: dict
    factors: bytes
    residuals: bytes

    def decode(self):
        h,w,mode=self.meta["height"],self.meta["width"],self.meta["mode"]
        c=len(mode)
        pairs=np.frombuffer(self.factors,dtype="<i2").reshape(c,h+w)
        pixels=np.empty((h,w,c),dtype=np.uint8)
        for i,pair in enumerate(pairs):
            start=i*(h*w+1)
            flag=self.residuals[start]
            if flag>3:
                raise ValueError("Unknown residual filter.")
            err=np.frombuffer(self.residuals,dtype=np.uint8,count=h*w,offset=start+1).reshape(h,w).copy()
            if flag&2:
                np.cumsum(err,axis=0,dtype=np.uint8,out=err)
            if flag&1:
                np.cumsum(err,axis=1,dtype=np.uint8,out=err)
            pixels[:,:,i]=_predict(pair,h)+err
        if c>=3:
            pixels[:,:,0]+=pixels[:,:,1]
            pixels[:,:,2]+=pixels[:,:,1]
        if _checksum(pixels,mode)!=self.meta["sha256"]:
            raise ValueError("Pixel verification failed. Choose an intact lossless file.")
        return Restored(pixels,mode)


def read_lossless(z):
    """Only called after bounded_bytes has checked the ZIP directory."""
    if len(z.infolist())!=3 or set(z.namelist())!={MANIFEST,FACTORS,ERRORS}:
        raise ValueError("Unexpected lossless archive entries.")
    for info in z.infolist():
        if (info.orig_filename!=info.filename or info.flag_bits or info.compress_type!=ZIP_DEFLATED
                or info.compress_size<1 or info.file_size>1100*info.compress_size):
            raise ValueError("Invalid lossless archive entry.")
    if z.getinfo(MANIFEST).file_size>1024:
        raise ValueError("Unexpected manifest length.")
    m=json.loads(read_member(z,MANIFEST).decode(),object_pairs_hook=unique_object)
    require_keys(m,"format version algorithm width height mode precision params sha256","lossless manifest")
    if (m["format"]!="VectorCompress" or m["version"]!=4 or m["algorithm"]!=ALGORITHM
        or m["mode"] not in MODES or m["params"]!={"rank":1} or m["precision"]!="Q12/Q5"):
        raise ValueError("Unsupported lossless format.")
    h=integer(m["height"],1,16384,"Height")
    w=integer(m["width"],1,16384,"Width")
    c=len(m["mode"])
    if (h*w>MAX_PIXELS or z.getinfo(FACTORS).file_size!=2*c*(h+w)
            or z.getinfo(ERRORS).file_size!=c*(h*w+1)):
        raise ValueError("Invalid lossless image dimensions or byte counts.")
    return LosslessModel(m,read_member(z,FACTORS),read_member(z,ERRORS))
