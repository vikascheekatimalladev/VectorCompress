"""Compatibility reader for v1, v2 and v3. The legacy v1 writer uses an outer ZIP and a bounded NPZ.

No archive is extracted to a directory. Expected shapes are derived from
metadata before allocating matrices. No Python objects are deserialised.
"""
import io
import json
import math
import struct
import zipfile
import zlib
import numpy as np

from core.images import MAX_SIDE,MAX_WORK,integer,Frame
from core.svd_engine import Model,dtype_of
from core.pca_engine import patch_shape

from .decoder import LoadedSVD, bounded_bytes, read_member, read_svd, unique_object
from .format import MAX_FILE, MAX_DATA, MAX_META, MAX_RATIO
from .serializer import write_atomic
from .lossless import ERRORS, LosslessModel, Restored, read_lossless

MEMBERS={"metadata.json","numerical_data.npz"}


def _check_archive(z,names,limit):
    infos=z.infolist()
    if len(infos)!=len(names) or {i.filename for i in infos}!=set(names):
        raise ValueError("Missing, unexpected or duplicate archive entry.")
    if sum(i.file_size for i in infos)>limit:
        raise ValueError("Archive exceeds the expanded size limit.")
    for i in infos:
        if (i.flag_bits&1 or i.compress_type not in (0,8) or i.orig_filename!=i.filename
                or i.file_size > MAX_RATIO*i.compress_size):
            raise ValueError("Unsupported archive entry.")


def _schema(m):
    if not isinstance(m,dict) or type(m.get("version")) is not int or m["version"]!=1:
        raise ValueError("Unsupported VCOMP version.")
    mode=m["mode"]
    if mode not in ("L","LA","RGB","RGBA"):
        raise ValueError("Unsupported channel configuration.")
    h,w=[integer(m[key],1,MAX_SIDE,key) for key in ("height","width")]
    c=integer(m["channels"],1,3,"Channels")
    if c!=(1 if mode.startswith("L") else 3) or h*w>MAX_WORK:
        raise ValueError("Invalid dimensions or channel count.")
    dtype=dtype_of(m["precision"])
    p=m["params"]
    if not isinstance(p,dict):
        raise ValueError("Missing parameters.")
    shapes={}
    if m["algorithm"]=="svd":
        k=integer(p["rank"],1,min(h,w),"Rank")
        shapes=dict(u=(c,h,k),s=(c,k),vt=(c,k,w))
    elif m["algorithm"]=="pca":
        ny,nx,n,d=patch_shape(c,h,w,p["side"])
        k=integer(p["components"],1,min(128,n-1,d),"Components")
        shapes=dict(mean=(d,),axes=(k,d),scores=(n,k))
    elif m["algorithm"] in ("adaptive","uniform"):
        from core.adaptive import geometry
        ny,nx,_=geometry(c,h,w,p["tile_h"],p["tile_w"])
        size=integer(p["values"],0,MAX_DATA//dtype.itemsize,"Factor count")
        shapes=dict(packed=(size,))
    else:
        raise ValueError("Unknown algorithm.")
    spec={k:(shape,dtype) for k,shape in shapes.items()}
    if "packed" in spec:
        spec["ranks"]=((c,ny,nx),np.dtype("uint16"))
    if mode.endswith("A"):
        spec["alpha"]=((h,w),np.dtype("uint8"))
    if sum(math.prod(sh)*dt.itemsize for sh,dt in spec.values())>MAX_DATA:
        raise ValueError("The model exceeds 56 MiB. Reduce the rank, precision or image dimensions.")
    return spec


def _valid_arrays(arrays,schema):
    if set(arrays)!=set(schema):
        raise ValueError("Unexpected numerical arrays.")
    for key,(shape,dt) in schema.items():
        a=arrays[key]
        if a.shape!=shape or a.dtype!=dt or not np.isfinite(a).all():
            raise ValueError(f"Invalid numerical data: {key}.")
        if key == "s" and (np.any(a < 0) or np.any(a[:,1:] > a[:,:-1])):
            raise ValueError("Expected nonnegative descending singular values.")
        if a.dtype.kind=="f" and np.max(np.abs(a),initial=0)>1e8:
            raise ValueError("Numerical magnitude outside supported range.")


def save_vcomp(model: Model, path=None) -> bytes:
    """Return full file bytes. Optional output paths are created exclusively."""
    _valid_arrays(model.arrays,_schema(model.meta))
    if "ranks" in model.arrays:
        from core.adaptive import validate_tiles
        validate_tiles(model)
    meta=json.dumps(model.meta,allow_nan=False,sort_keys=True,separators=(",",":")).encode()
    if len(meta)>MAX_META:
        raise ValueError("Metadata too large.")
    blob=io.BytesIO()
    np.savez_compressed(blob,**{k:np.ascontiguousarray(v) for k,v in model.arrays.items()})
    out=io.BytesIO()
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_STORED) as z:
        for name,payload in (("metadata.json",meta),("numerical_data.npz",blob.getvalue())):
            z.writestr(zipfile.ZipInfo(name),payload)
    raw=out.getvalue()
    if len(raw)>MAX_FILE:
        raise ValueError("File exceeds 64 MiB. Lower the rank or image size.")
    if path is not None:
        write_atomic(path, raw)
    return raw


def _read_model(raw):
    with zipfile.ZipFile(io.BytesIO(bounded_bytes(raw))) as z:
        if ERRORS in z.namelist():
            return read_lossless(z)
        if "numerical_data.npz" not in z.namelist():
            return read_svd(z)
        _check_archive(z,MEMBERS,MAX_FILE)
        if z.getinfo("metadata.json").file_size>MAX_META:
            raise ValueError("Metadata exceeds 64 KiB.")
        m=json.loads(read_member(z, "metadata.json").decode(),object_pairs_hook=unique_object)
        schema=_schema(m)
        packed=read_member(z, "numerical_data.npz")
    arrays={}
    with zipfile.ZipFile(io.BytesIO(bounded_bytes(packed))) as inner:
        _check_archive(inner,[k+".npy" for k in schema],MAX_DATA+16384)
        for key,(shape,dt) in schema.items():
            expected=math.prod(shape)*dt.itemsize
            name=key+".npy"
            if inner.getinfo(name).file_size>expected+1024:
                raise ValueError("Unexpected array size.")
            buf=io.BytesIO(read_member(inner, name))
            if np.lib.format.read_magic(buf)!=(1,0):
                raise ValueError("Expected NumPy v1 headers.")
            actual,fortran,typ=np.lib.format.read_array_header_1_0(buf,max_header_size=1024)
            if (fortran or actual!=shape or typ!=dt or typ.hasobject or
                    buf.tell()+expected!=buf.getbuffer().nbytes):
                raise ValueError("Inconsistent array header.")
            buf.seek(0)
            arrays[key]=np.load(buf,allow_pickle=False,max_header_size=1024)
    _valid_arrays(arrays,schema)
    model=Model(m,arrays)
    if "ranks" in arrays:
        from core.adaptive import validate_tiles
        validate_tiles(model)
    return model


def read_model(raw) -> Model | LoadedSVD | LosslessModel:
    try:
        from .recovery import split
        return _read_model(split(raw)[0])
    except (zipfile.BadZipFile,KeyError,TypeError,RuntimeError,UnicodeError,json.JSONDecodeError,
            IndexError,EOFError,OverflowError,OSError,zlib.error,SyntaxError,AssertionError,struct.error,RecursionError) as e:
        raise ValueError("Invalid, damaged or unsupported .vcomp archive.") from e


def load_vcomp(raw) -> Frame | Restored:
    """Reconstruct directly from bytes or a file path, independently of the source."""
    return read_model(raw).decode()
