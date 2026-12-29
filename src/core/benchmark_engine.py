"""Standalone, rate-controlled experiments using the production fitters and codecs."""
from dataclasses import asdict, dataclass
from statistics import median
from time import perf_counter_ns

import numpy as np

from .adaptive import fit_tiles
from .images import Source, integer, read_image
from .pca_engine import fit_pca
from .profiling import environment, memory, timed
from .quality_metrics import quality
from .storage_metrics import archive_metrics, block_budget
from .svd_engine import dtype_of, fit_svd
from storage.decoder import load_vcomp
from storage.serializer import serialize_block_model, serialize_vcomp

ALGORITHMS = ("SVD", "Uniform", "Adaptive")


@dataclass(frozen=True)
class Settings:
    percentages: tuple = (5,10,20,30,40)
    factor_budgets: tuple = ()
    methods: tuple = ALGORITHMS
    precision: str = "float32"
    solver: str = "Exact"
    block_h: int = 64
    block_w: int = 128
    max_rank: int = 64
    repeats: int = 3
    patch: int = 8
    components: int = 8
    pca: bool = True

    def targets(self, frame):
        dtype_of(self.precision)
        integer(self.repeats,1,10,"Repetitions")
        integer(self.block_h,1,128,"Block height")
        integer(self.block_w,1,128,"Block width")
        integer(self.max_rank,1,2048,"Maximum rank")
        integer(self.patch,1,32,"Patch side")
        integer(self.components,0,3072,"PCA components")
        if self.solver not in ("Exact","Randomized"):
            raise ValueError("Choose Exact or Randomized global SVD.")
        if not self.methods or not set(self.methods).issubset(ALGORITHMS) or len(set(self.methods)) != len(self.methods):
            raise ValueError("Choose at least one distinct compression method.")
        if not 1 <= len(self.percentages)+len(self.factor_budgets) <= 10:
            raise ValueError("Choose one to ten storage ceilings.")
        # The numerical ceiling reserves uncompressed alpha before buying any factors.
        alpha = frame.nbytes-frame.pixels.nbytes
        targets = set()
        for pct in self.percentages:
            try:
                targets.add(block_budget(frame,percent=pct)[0])
            except ValueError as exc:
                raise ValueError(f"{pct}% is invalid. {exc} Use explicit factor bytes to exclude alpha.") from exc
        for size in self.factor_budgets:
            size = integer(size,0,56*1024**2-alpha,"Factor budget")
            targets.add(size)
        return sorted(targets)


def _compression(source, method, budget, cfg):
    frame = source.frame
    c,h,w = frame.channels.shape
    alpha = frame.nbytes-frame.pixels.nbytes
    total = budget+alpha
    row = dict(algorithm=method, ceiling_pct=100*total/frame.nbytes, target_bytes=total,
               budget_bytes=budget, alpha_bytes=alpha, pixel_bytes=frame.nbytes,
               precision=cfg.precision, solver=cfg.solver if method=="SVD" else "Exact",
               cap=cfg.max_rank, block_h=cfg.block_h if method!="SVD" else None,
               block_w=cfg.block_w if method!="SVD" else None, status="ok")
    ranks = None
    if method == "SVD":
        n = min(h,w,cfg.max_rank,384 if cfg.solver=="Randomized" else 2048)
        k = min(n,budget//(c*(h+w+1)*dtype_of(cfg.precision).itemsize))
        if not k:
            row.update(status="No rank-one v2 representation fits")
            return row,None,None
    with memory(row):
        start = perf_counter_ns()
        if method == "SVD":
            spec = timed(row,"decomposition_ms",fit_svd,frame,cfg.solver,n)
            model = timed(row,"allocation_ms",spec.select,k,cfg.precision)
            raw = timed(row,"serialization_ms",serialize_vcomp,source,spec,k,cfg.precision)
            row.update(rank=k,common_rank=k)
        else:
            tiles = timed(row,"decomposition_ms",fit_tiles,frame,cfg.block_h,cfg.block_w)
            model = timed(row,"allocation_ms",tiles.allocate,budget,cfg.precision,0,
                          min(cfg.max_rank,cfg.block_h,cfg.block_w),method=="Uniform",legacy=False)
            model.meta["params"]["target_bytes"] = total
            raw = timed(row,"serialization_ms",serialize_block_model,source,tiles,model)
            ranks = model.arrays["ranks"]
            row.update(rank=float(ranks.mean()),common_rank=model.meta["params"]["common_rank"])
        row["compression_ms"] = (perf_counter_ns()-start)/1e6
        stored = timed(row,"deserialization_ms",load_vcomp,raw)
        restored = timed(row,"reconstruction_ms",stored.decode)
        row["processing_ms"] = (perf_counter_ns()-start)/1e6
    expected = model.decode()
    if not np.array_equal(expected.pixels,restored.pixels) or not np.array_equal(frame.alpha,restored.alpha):
        raise ArithmeticError("Decoded samples disagree with the pre-serialization reconstruction.")
    if model.factor_bytes > budget:
        raise ArithmeticError("Allocation exceeded its numerical ceiling.")
    row.update(factor_bytes=model.factor_bytes, unused_bytes=budget-model.factor_bytes,
               **quality(frame,restored), **archive_metrics(source,model.factor_bytes+alpha,raw))
    row["sse"] = round(row["mse"]*frame.pixels.size)
    return row,raw,ranks


def _pca(source,cfg):
    row = dict(patch_h=cfg.patch,patch_w=cfg.patch,precision=cfg.precision)
    with memory(row):
        start = perf_counter_ns()
        study = timed(row,"pca_ms",fit_pca,source.frame,cfg.patch)
        k = min(cfg.components,study.fit.rank)
        result = timed(row,"reconstruction_ms",study.reconstruct,k,cfg.precision)
        row["processing_ms"] = (perf_counter_ns()-start)/1e6
    row.update(patches=study.data.grid.count,features=study.data.grid.features,components=k,
               rank=study.fit.rank,explained_fraction=(float(study.fit.cumulative[k-1]) if k else
                                                     0.0 if study.fit.rank else None),
               **quality(source.frame,result))
    return row,study.fit.cumulative.tolist()


def _aggregate(rows):
    # Keep one real archive's size and all its size-derived statistics together.
    result = rows[-1].copy()
    for key,value in result.items():
        if value is not None and key.endswith(("_ms","_mib")):
            result[key] = median(r[key] for r in rows)
    result["repetitions"] = len(rows)
    return result


def prepare(data,name,repeats=3,mode="Auto",max_side=None):
    """Measure decoding separately when original encoded bytes are available."""
    integer(repeats,1,10,"Repetitions")
    rows = []
    for i in range(repeats+1):
        t = {}
        source = read_image(data,name,mode,max_side,timings=t)
        if i:
            rows.append(t)
    return source,{key:median(r[key] for r in rows) for key in rows[0]}


def benchmark(source: Source, cfg=Settings(), category="Upload", *, preparation=None,
              save_archive=None, progress=None):
    """Warm each configuration once. Refit each measured trial, including block baselines."""
    frame = source.frame
    budgets = cfg.targets(frame)
    c,h,w = frame.channels.shape
    identity = dict(image=source.name,category=category,width=w,height=h,mode=frame.mode)
    runs,rows,skipped,maps = [],[],[],{}
    total = len(budgets)*len(cfg.methods)+int(cfg.pca)
    done = 0
    for budget in budgets:
        for method in cfg.methods:
            warm = _compression(source,method,budget,cfg)[0]
            if warm["status"]!="ok":
                skipped.append({**identity,**warm})
            else:
                trials = []
                for i in range(cfg.repeats):
                    row,raw,ranks = _compression(source,method,budget,cfg)
                    trials.append({**identity,**row})
                    runs.append(dict(**trials[-1],trial=i+1))
                summary = _aggregate(trials)
                if method=="Adaptive":
                    maps[str(budget)] = ranks.mean(axis=0).tolist()
                if save_archive:
                    summary["archive"] = save_archive(summary,raw)
                rows.append(summary)
                del raw,ranks
            done += 1
            if progress:
                progress(done,total)
    pca,curve,pca_runs,pca_note = None,[],[],None
    if cfg.pca:
        try:
            _pca(source,cfg)
            for i in range(cfg.repeats):
                row,curve = _pca(source,cfg)
                pca_runs.append(dict(**identity,**row,trial=i+1))
            pca = _aggregate(pca_runs)
            pca.pop("trial")
        except ValueError as exc:
            pca_note = str(exc)
        if progress:
            progress(total,total)
    return dict(settings=asdict(cfg),source=identity,environment=environment(),
                preparation=preparation,rows=rows,trials=runs,skipped=skipped,
                heatmaps=maps,pca=pca,pca_trials=pca_runs,cumulative=curve,pca_note=pca_note)


def interpret(rows):
    """Interpret only measured rows for one image and one factor ceiling."""
    if not rows:
        return "No feasible allocation for this ceiling."
    if len(rows)==1:
        return "Only one method was measured at this ceiling."
    statements = []
    for field,label,unit in (("mse","Lowest MSE",""),("vcomp_bytes","Smallest archive"," B"),
                              ("processing_ms","Fastest round trip"," ms")):
        value = min(r[field] for r in rows)
        names = " and ".join(r["algorithm"] for r in rows if r[field]==value)
        formatted = f"{value:,}" if field=="vcomp_bytes" else f"{value:,.2f}"
        statements.append(f"{label} came from {names} ({formatted}{unit}).")
    methods = {r["algorithm"]:r for r in rows}
    if {"Uniform","Adaptive"} <= methods.keys():
        a,u = methods["Adaptive"],methods["Uniform"]
        statements.append(f"Adaptive minus uniform was {a['mse']-u['mse']:+.2f} MSE, "
                          f"{a['factor_bytes']-u['factor_bytes']:+,} factor bytes and "
                          f"{a['processing_ms']-u['processing_ms']:+.2f} ms.")
    return " ".join(statements)


def compare_content(rows, budget):
    """Summarize paired changes, disclosing any mismatched factor spend."""
    pairs = {}
    for r in rows:
        if int(r["budget_bytes"])==budget:
            pairs.setdefault(r["image"],{})[r["algorithm"]] = r
    changes = []
    for name,pair in pairs.items():
        if {"Adaptive","Uniform"} <= pair.keys():
            a,u = pair["Adaptive"],pair["Uniform"]
            if float(u["mse"])>0:
                changes.append((100*(1-float(a["mse"])/float(u["mse"])),name,
                                int(a["factor_bytes"])-int(u["factor_bytes"])))
    if len(changes)<2:
        return ""
    def describe(point):
        saving,name,gap = point
        return f"{saving:.2f}% for {name} ({gap:+,} factor bytes)"
    return ("Across the recorded images, the MSE reduction from uniform to adaptive ranged from "
            +describe(min(changes))+" to "+describe(max(changes))+
            ". Parentheses show the extra factor storage used by adaptive.")
