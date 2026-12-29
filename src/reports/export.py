"""Self-contained reports. No source filenames are used as output paths."""
from base64 import b64encode
import csv
from html import escape
from io import StringIO
import json,math
import numpy as np


def clean(obj):
    if isinstance(obj,np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj,np.generic):
        return clean(obj.item())
    if isinstance(obj,float) and not math.isfinite(obj):
        return "Infinity" if obj>0 else "Unavailable"
    if isinstance(obj,dict):
        return {str(k):clean(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):
        return [clean(x) for x in obj]
    return obj


def dumps(x):
    return json.dumps(clean(x),allow_nan=False,ensure_ascii=False,indent=2)


def json_report(lab):
    r=lab.last
    if r is None:
        raise ValueError("Run an experiment first.")
    return dumps(dict(input=dict(name=lab.source.name,**lab.source.meta),model=r.meta,
                      measurements=r.stats,analysis=r.details,history=lab.history)).encode()


def csv_report(lab):
    buf=StringIO(newline="")
    records=clean(lab.history)
    if not records:
        raise ValueError("Run an experiment first.")
    fields=list(dict.fromkeys(k for row in records for k in row))
    writer=csv.DictWriter(buf,fieldnames=fields)
    writer.writeheader()
    for row in records:
        writer.writerow({**row,"parameters":json.dumps(row["parameters"],sort_keys=True)})
    return buf.getvalue().encode("utf-8-sig")


def html_report(lab):
    data=json.loads(json_report(lab))
    s,model=data["measurements"],data["model"]
    def table(obj):
        rows=[]
        for k,v in obj.items():
            val=f"{v:.7g}" if isinstance(v,float) else ("n/a" if v is None else str(v))
            rows.append(f"<tr><th>{escape(k.replace('_',' '))}</th><td>{escape(val)}</td></tr>")
        return "<table>"+"".join(rows)+"</table>"
    method={"svd":"Truncated singular value decomposition per channel",
            "uniform":"Uniform rank per tile, clipped at image edges",
            "adaptive":"Greedy marginal squared error reduction per factor byte",
            "pca":"Principal component analysis of centred non-overlapping patches"}[s["algorithm"]]
    preview=""
    for name,f in [("Working reference",lab.source.frame),("Reconstruction",lab.last.frame)]:
        uri=b64encode(f.png()).decode("ascii")
        preview+=f'<figure><img alt="{name}" src="data:image/png;base64,{uri}"><figcaption>{name}</figcaption></figure>'
    details=data["analysis"].copy()
    if "singular_values" in details:
        values=details.pop("singular_values")
        k=s["rank"]
        details["first 12 singular values by channel"]=[[round(v,5) for v in row[:12]] for row in values]
        details["rank interpretation"]="partial spectrum only" if details.get("partial") else "full spectrum"
        details["retained squared energy fraction by channel"]=[
            round(min(1.,sum(t*t for t in row[:k])/float(np.sum(channel.astype(float)**2))),7) if channel.any() else 1.
            for row,channel in zip(values,lab.source.frame.channels)]
    for key in ["rank_map","block_mse","complexity","ranks","block_sse","discarded","energy"]:
        if key in details:
            a=np.asarray(details.pop(key))
            details[key+" (min, mean, max)"]=[round(float(v),5) for v in (a.min(),a.mean(),a.max())]
    if "explained_variance" in details:
        details["first 12 variance ratios"]=[round(v,6) for v in details.pop("explained_variance")[:12]]
        for key,label in (("variance","sample variances"),("cumulative","cumulative shares"),
                          ("feature_mse","padded patch MSE values starting at k=0")):
            if key in details:
                details["first 12 "+label]=[round(v,6) for v in details.pop(key)[:12]]
    history=[]
    for row in data["history"]:
        values=(row["algorithm"],row["rank"],row["factor_bytes"],row["vcomp_bytes"],row["mse"],row["psnr"],row["ssim"])
        history.append("<tr>"+"".join("<td>"+escape(f"{v:.4f}" if isinstance(v,float) else "n/a" if v is None else str(v))+"</td>" for v in values)+"</tr>")
    records="".join(history)
    if s["vcomp_bytes"] is None:
        storage=(f'Theoretical matrix factors occupy <b>{s["factor_bytes"]:,} bytes</b> at {s["precision"]} precision. '
                 'No encoded file size was measured. The PNG preview has its own encoding.')
    else:
        msg="smaller than" if s["saved_pct"]>0 else "the same size as" if s["saved_pct"]==0 else "larger than"
        storage=(f'The saved file occupies <b>{s["vcomp_bytes"]:,} bytes</b> and is {msg} the {s["source_bytes"]:,}-byte upload. '
                 'Factor estimates use the working pixels as the baseline. Measured savings use the original file. Resizing or mode changes affect this comparison.')
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>VectorCompress experiment</title>
<style>body{{max-width:900px;margin:5% auto;padding:0 22px;font:16px/1.55 system-ui;color:#173337}}
h1,h2{{letter-spacing:-.04em}}h2{{margin-top:34px}}strong,figcaption{{color:#087666}}.history{{table-layout:auto;font-size:13px;font-variant-numeric:tabular-nums}}.history th{{width:auto;color:#fff;background:#154942}}.history tr:nth-child(odd){{background:#f1f7f6}}.scroll{{overflow:auto}}
main{{display:flex;gap:12px}}figure{{width:49%;margin:0}}img{{width:100%}}td,th{{text-align:left;padding:6px;border-bottom:1px solid #dae4e3;overflow-wrap:anywhere}}th{{width:35%}}table{{width:100%;table-layout:fixed}}tr,main{{break-inside:avoid}}h2{{break-after:avoid}}</style>
<strong>VECTORCOMPRESS &nbsp; / &nbsp; EXPERIMENT REPORT</strong>
<h1>{method}</h1><p>{escape(lab.source.name)} · {model["width"]} × {model["height"]} · {model["mode"]}</p>
<main>{preview}</main>
<p>{storage}</p>
<h2>Session comparison</h2><div class="scroll"><table class="history"><thead><tr><th>Method</th><th>Rank or PCs</th><th>Factor bytes</th><th>File bytes</th><th>MSE</th><th>PSNR (dB)</th><th>SSIM</th></tr></thead><tbody>{records}</tbody></table></div>
<p>Rank is per channel for SVD and the mean over channel tiles for block methods. The PCA count refers to principal directions across patches. A smaller pixel error need not mean fewer file bytes.</p>
<h2>Input and settings</h2>{table({**data["input"],"precision":model["precision"],**model["params"]})}
<h2>Measurements</h2>{table(s)}
<p>Quality uses the 8-bit working copy. Alpha is preserved separately. SSIM needs both dimensions ≥3.
Infinite PSNR denotes an exact pixel match. Timing is in milliseconds. Decompositions may be reused across ranks. Peak memory, when available, covers the entire process lifetime.</p>
<h2>Numerical analysis</h2>{table(details)}
<p>Block ranks are averaged over channels and tiles. Adaptive allocation is experimental.
A factor budget excludes the archive headers, rank table and alpha. Results apply only to this image and configuration.</p>
<p>Full numerical series are available in the JSON export. The CSV records up to 30 recent runs.</p></html>""".encode()
