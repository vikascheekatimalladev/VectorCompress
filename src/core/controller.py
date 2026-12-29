"""Session-local orchestration and bounded caches. The backend has no Streamlit imports."""
from dataclasses import dataclass
import sys
from time import perf_counter
import numpy as np
from .images import Source,Frame
from .svd_engine import Model,fit_svd
from .pca_engine import fit_pca
from .metrics import quality,byte_metrics
from .compression_studio import Preview, RankStudy
from .storage_metrics import storage_metrics


@dataclass
class Result:
    model: Model
    frame: Frame
    stats: dict
    details: dict
    archive: bytes

    @property
    def meta(self) -> dict:
        return self.model.meta


def process_peak():
    """Process lifetime peak resident memory, if the platform reports it."""
    if sys.platform in ("linux","darwin"):
        import resource
        value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform=="darwin" else value*1024)
    try:
        import psutil
    except ImportError:
        return None
    try:
        return getattr(psutil.Process().memory_info(),"peak_wset",None)
    except (OSError,psutil.Error):
        return None


class Studio:
    def __init__(self,source: Source):
        self.source=source
        self.cache={}
        self.history=[]
        self.last=None
        self.uniform_archive=None
        self._study: RankStudy | None = None
        self.svd_archive: bytes | None = None

    def _identity(self):
        from hashlib import blake2b
        frame = self.source.frame
        digest = blake2b(np.ascontiguousarray(frame.pixels), digest_size=16)
        if frame.alpha is not None:
            digest.update(np.ascontiguousarray(frame.alpha))
        return id(self.source), frame.mode, frame.pixels.shape, digest.digest()

    def _check_active(self):
        if not self.cache or next(iter(self.cache))[0] != self._identity():
            raise ValueError("The image changed. Refresh the preview before export.")

    def cached(self,key,fn):
        identity = self._identity()
        if self.cache and next(iter(self.cache))[0] != identity:
            self.last = self.uniform_archive = None
            self.history.clear()
        key = (identity, key)
        # Keep just one transform per active working image.
        if key not in self.cache:
            self.cache.clear()
            self._study = None
            self.svd_archive = None
            self.cache[key]=fn()
        return self.cache[key]

    def svd(self,method="Exact",cap=64):
        return self.cached(("svd",method,cap if method=="Randomized" else None),
                           lambda:fit_svd(self.source.frame,method,cap))

    def rank_study(self, method: str = "Exact", cap: int | None = None) -> RankStudy:
        """Use the session's current decomposition for interactive PNG previews."""
        spec = self.svd(method, cap)
        if self._study is None or self._study.spec is not spec:
            self._study = RankStudy(self.source, spec)
        return self._study

    def preview_svd(self, k: int, method: str = "Exact", cap: int | None = None,
                    precision: str = "float32") -> Preview:
        """Record a preview once, without serializing factors on slider events."""
        result = self.rank_study(method, cap).preview(k, precision)
        if self.last is not result:
            self.history.append(dict(**result.stats, parameters=result.meta["params"]))
            del self.history[:-30]
            self.last = result
            self.svd_archive = None
            self.uniform_archive = None
        return result

    def export_svd(self) -> bytes:
        """Serialize only the active slider result, reusing its cached spectrum."""
        from storage.serializer import serialize_vcomp
        self._check_active()
        result = self.last
        if (not isinstance(result, Preview) or self._study is None
                or result.meta["params"]["solver"] != self._study.spec.method
                or result.meta["params"]["cap"] != self._study.limit):
            raise ValueError("Select a rank and preview the SVD image first.")
        if self.svd_archive is None:
            k, precision = result.stats["rank"], result.stats["precision"]
            start = perf_counter()
            raw = serialize_vcomp(self.source, self._study.spec, k, precision)
            metrics = storage_metrics(self.source, k, precision, raw)
            metrics["serialization_ms"] = (perf_counter() - start)*1000
            result.stats.update(metrics)
            self.history[-1].update(metrics)
            self.svd_archive = raw
        return self.svd_archive

    def pca(self,side=8):
        """Retain the earlier repeated-edge dataset for legacy comparisons."""
        return self.cached(("pca",side),lambda:fit_pca(self.source.frame,side,padding="edge"))

    def patch_study(self, side=8, solver="SVD"):
        """Retain one centred fit. Component count and projection precision are independent."""
        from .images import integer
        side = integer(side,1,32,"Patch side")
        frame = self.source.frame
        key = ("patch-study",side,solver)
        return self.cached(key,lambda:fit_pca(frame,side,solver=solver))

    def preview_pca(self, k, side=8, solver="SVD", precision="float64"):
        from .pca_studio import patch_preview
        study = self.patch_study(side,solver)
        result = patch_preview(self.source,study,k,precision)
        if self.last is not result:
            self.last = result
            self.uniform_archive = None
            self.history.append(dict(**result.stats,parameters=result.meta["params"]))
            del self.history[:-30]
        return result

    def export_pca(self) -> bytes:
        """Use the existing v1 writer only for representations it can already decode."""
        from .pca_studio import PatchPreview
        from storage.vcomp import save_vcomp
        self._check_active()
        result = self.last
        if not isinstance(result,PatchPreview) or not result.exportable:
            raise ValueError("The existing file format requires 2–16 px patches and 1–128 components.")
        study = next(iter(self.cache.values()),None)
        if getattr(study,"preview",None) is not result:
            raise ValueError("Refresh the PCA preview before exporting it.")
        if result.archive is None:
            model = study.select(result.stats["rank"],result.stats["precision"])
            model.meta["source"] = {k:self.source.meta[k] for k in
                                    ("width","height","mode","format","file_bytes","resized")}
            result.archive = save_vcomp(model)
            result.stats.update(byte_metrics(self.source,model,len(result.archive)))
            self.history[-1].update(result.stats)
        return result.archive

    def evaluate(self,model,seconds,details,spec=None):
        start=perf_counter()
        frame=model.decode()
        ms=(perf_counter()-start)*1000
        scores=quality(self.source.frame,frame)
        from storage.vcomp import save_vcomp
        model.meta["source"]={k:self.source.meta[k] for k in ("width","height","mode","format","file_bytes","resized")}
        start=perf_counter()
        self.svd_archive = None
        if spec is not None:
            from storage.serializer import serialize_vcomp
            rank = model.meta["params"]["rank"]
            precision = model.meta["precision"]
            archive = serialize_vcomp(self.source, spec, rank, precision)
            sizes = storage_metrics(self.source, rank, precision, archive)
        else:
            archive = save_vcomp(model)
            sizes = byte_metrics(self.source, model, len(archive))
            sizes["precision"] = model.meta["precision"]
        serial_ms=(perf_counter()-start)*1000
        params=model.meta["params"]
        stats=dict(peak_process_bytes=process_peak(),algorithm=model.meta["algorithm"],rank=params.get("rank",params.get("components")),
                   decomposition_ms=seconds*1000,reconstruction_ms=ms,
                   serialization_ms=serial_ms,**scores,**sizes)
        if model.meta["algorithm"]=="svd":
            stats["rank_at_tolerance"]=", ".join(map(str,details["rank"]))
            stats["partial_spectrum"]=details["partial"]
        if model.meta["algorithm"]=="pca":
            stats["retained_variance"]=details["retained_variance"]
        record=dict(**stats,parameters=params)
        if not self.history or self.history[-1]!=record:
            self.history.append(record)
            del self.history[:-30]
        self.last=Result(model,frame,stats,details,archive)
        self.uniform_archive=None
        return self.last

    def run_svd(self,k,method="Exact",cap=64,precision="float32"):
        spec=self.svd(method,cap)
        return self.evaluate(spec.select(k,precision),spec.seconds,spec.summary(),spec)

    def run_pca(self,k,side=8,precision="float32"):
        p=self.pca(side)
        details=dict(explained_variance=p.ratios.tolist(),retained_variance=float(p.ratios[:k].sum()),
                     patches=len(p.scores),features=len(p.mean))
        return self.evaluate(p.select(k,precision),p.seconds,details)

    def block_study(self, height=32, width=32, precision="float32"):
        """Cache one fit per source, geometry and precision, excluding the budget."""
        from .adaptive_engine import BlockStudy
        from .images import integer
        from .svd_engine import dtype_of
        height = integer(height,1,128,"Block height")
        width = integer(width,1,128,"Block width")
        dtype_of(precision)
        frame = self.source.frame
        key = ("block-study",height,width,precision)
        return self.cached(key, lambda: BlockStudy(self.source, height, width, precision))

    def current_blocks(self):
        """Return the active comparison or reject requests for discarded results."""
        from .adaptive_engine import BlockStudy
        study = next(iter(self.cache.values()),None)
        if not isinstance(study, BlockStudy) or not study.contains(self.last):
            raise ValueError("Compare allocations first.")
        return study

    def compare_blocks(self, height=32, width=32, precision="float32", *, total_bytes=None,
                       percent=None, minimum=0, maximum=None, export=False):
        """Measure one shared budget and optionally generate the two version 3 files."""
        study = self.block_study(height,width,precision)
        pair = study.compare(total_bytes=total_bytes, percent=percent, minimum=minimum, maximum=maximum)
        if export:
            from storage.serializer import serialize_blocks
            from .storage_metrics import archive_metrics
            for r in pair:
                if r.archive is None:
                    start = perf_counter()
                    raw = serialize_blocks(study,r)
                    r.stats.update(archive_metrics(self.source,r.stats["estimated_bytes"],raw))
                    r.stats["serialization_ms"] = (perf_counter()-start)*1000
                    r.archive = raw
        if self.last is not pair[1]:
            for r in pair:
                self.history.append(dict(**r.stats, parameters=r.meta["params"]))
            del self.history[:-30]
        else:
            for record, r in zip(self.history[-2:], pair):
                record.update(r.stats)
        self.last = pair[1]
        self.uniform_archive = pair[0].archive
        return pair

    def blocks(self,height=32,width=32):
        from .adaptive import fit_tiles
        return self.cached(("blocks",height,width),lambda:fit_tiles(self.source.frame,height,width))

    def run_blocks(self,budget,height=32,width=32,precision="float32",minimum=0,maximum=None):
        tiles=self.blocks(height,width)
        pair=[]
        for uniform in (True,False):
            start=perf_counter()
            model=tiles.allocate(budget,precision,minimum,min(height,width) if maximum is None else maximum,uniform)
            details=dict(allocation_ms=(perf_counter()-start)*1000)
            result=self.evaluate(model,tiles.seconds,details)
            result.details.update(tiles.maps(model,result.frame))
            result.stats["rank"]=float(model.arrays["ranks"].mean())
            result.stats["budget_bytes"]=budget
            self.history[-1].update(result.stats)
            pair.append(result)
        self.uniform_archive=pair[0].archive
        return pair

    def benchmark(self,ranks=(2,8,24),side=8,components=6,tile=32,budget=None,precision="float32"):
        from .pca_engine import patch_shape
        frame=self.source.frame
        c,h,w=frame.channels.shape
        limit=min(h,w)
        method="Randomized" if limit>768 else "Exact"
        cap=min(limit,384)
        results=[]
        def add(r):
            results.append(dict(r.stats))
        from .images import integer
        from .adaptive import geometry
        if not 1<=len(ranks)<=6:
            raise ValueError("Choose 1–6 ranks.")
        integer(components,1,128,"PCA components")
        integer(side,2,16,"Patch side")
        if budget is not None:
            integer(budget,0,56*1024**2,"Factor budget")
        geometry(c,h,w,tile,tile)
        if h>side or w>side:
            patch_shape(c,h,w,side)
        for k in ranks:
            integer(k,1,cap if method=="Randomized" else limit,"SVD rank")
        for k in sorted(set(ranks)):
            add(self.run_svd(k,method,cap,precision))
        if h>side or w>side:
            _,_,n,d=patch_shape(c,h,w,side)
            add(self.run_pca(min(components,n-1,d,128),side,precision))
        factors = frame.pixels.nbytes//2 if budget is None else budget
        target = factors + frame.nbytes - frame.pixels.nbytes
        for r in self.compare_blocks(tile,tile,precision,total_bytes=target,export=True):
            add(r)
        return results
