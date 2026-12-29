"""Presentation for the block-SVD experiment. All numerical work lives in core."""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from core.adaptive_engine import BlockStudy
from core.block_processor import block_sizes
from core.controller import Studio
from core.storage_metrics import block_budget
from visualization.previews import comparison, overlay
from .studio import source_controls, show_chart


def _settings(lab: Studio):
    frame = lab.source.frame
    c, h, w = frame.channels.shape
    alpha = 0 if frame.alpha is None else frame.alpha.nbytes
    st.text(lab.source.name)
    st.caption(f"{w:,} × {h:,} · {frame.mode} · {c} SVD channel(s) · "
               f"{lab.source.meta['file_bytes']:,} B uploaded · {frame.nbytes:,} B decoded")
    with st.expander("Upload or change image"):
        source_controls("adaptive_source")
    sizes = block_sizes(frame)
    default = min(range(len(sizes)), key=lambda i: abs(sizes[i]-32))
    with st.container(border=True):
        left, mid, right = st.columns(3)
        side = left.selectbox("Block side (pixels)", sizes, index=default)
        precision = mid.selectbox("Number precision", ["float32","float64"], key="block_precision")
        focus = right.selectbox("Inspect method", ["Adaptive","Uniform"])
        left, mid, right = st.columns(3)
        maximum = int(mid.number_input("Maximum rank", 1, side, side, key=f"max_block_{side}"))
        minimum = int(right.number_input("Minimum rank", 0, maximum, 0, key=f"min_block_{maximum}"))
        unit = left.selectbox("Budget unit", ["% of decoded pixels","Total bytes","Factor bytes"])
        if unit.startswith("%"):
            pct = st.slider("Space for image data (%)", 0.0, 100.0, 50.0, 0.5)
            factor, _ = block_budget(frame, percent=pct)
        else:
            reserve = alpha if unit == "Factor bytes" else 0
            value = int(st.number_input(unit, 0, 56*1024**2-reserve,
                        max(0, frame.nbytes//2-reserve), key=f"{unit}_{st.session_state.revision}"))
            factor, _ = block_budget(frame, total_bytes=value+reserve)
        st.caption(f"Target {factor+alpha:,} B · {factor:,} B for factors · {alpha:,} B reserved for alpha. "
                   "The index, manifest and ZIP encoding affect the final download separately.")
    return side, precision, factor+alpha, minimum, maximum, focus


def _lines(series, x_label, y_label):
    fig = go.Figure()
    for name, x, y in series:
        vals = [v if v is not None and math.isfinite(v) else None for v in y]
        fig.add_scatter(name=name, x=x, y=vals, mode="lines+markers" if len(x)<30 else "lines",
                        line=dict(color="#cb692a" if name=="Uniform" else "#2559e8"))
    show_chart(fig, x_label, y_label, 300)


def _summary(pair):
    u, a = pair
    st.header("Compare reconstructions")
    rows = []
    for r in pair:
        s = r.stats
        rows.append({"Method":s["algorithm"].title(),"Mean rank":s["rank"],
                     "Factor bytes":s["factor_bytes"],"Unused bytes":s["unused_bytes"],
                     "Total used %":s["utilization_pct"],"Factors + alpha (B)":s["estimated_bytes"],
                     "Raw savings %":s["estimated_savings"],"File bytes":s["vcomp_bytes"],
                     "Squared error":s["sse"],"MSE":s["mse"],"PSNR (dB)":s["psnr"],"SSIM":s["ssim"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    delta = a.stats["factor_bytes"] - u.stats["factor_bytes"]
    st.write(f"Uniform rank **{u.stats['common_rank']}** clips to each block's numerical rank. "
             f"Adaptive minus uniform factor bytes **{delta:+,} B**.")
    if a.stats["next_cost"] is not None:
        st.caption(f"The next greedy component costs {a.stats['next_cost']:,} B. "
                   f"Only {a.stats['unused_bytes']:,} B remain.")
    st.caption("Squared error uses floating-point blocks before rounding. MSE, PSNR and SSIM use "
               "displayed colour samples. Exact matches have infinite PSNR. SSIM needs sides of at least 3.")
    metric = st.selectbox("Compare quality", ["MSE","PSNR (dB)","SSIM","Squared error"])
    vals = [row[metric] for row in rows]
    if all(v is not None and math.isfinite(v) for v in vals):
        fig = go.Figure(go.Bar(x=["Uniform","Adaptive"],y=vals,marker_color=["#cb692a","#2559e8"]))
        show_chart(fig, "Allocation", metric, 240)
    else:
        st.caption("See the table for infinite or unavailable scores.")


def _inspect(study: BlockStudy, pair, focus):
    t = study.tiles
    c, ny, nx = t.shape
    st.header("Inspect the block grid")
    original = t.frame.image()
    left, right = st.columns([1.4,1])
    left.image(overlay(original,t.height,t.width), caption=f"{ny} rows × {nx} columns",
               width="stretch")
    names = ["Gray"] if c == 1 else ["Red","Green","Blue"]
    channel = names.index(right.selectbox("Channel", names))
    idx = int(right.number_input("Block index", 0, ny*nx-1, 0, key=f"block_id_{ny}_{nx}"))
    info = study.inspect(channel,idx)
    x,y,h,w = info["col"],info["row"],info["height"],info["width"]
    right.image(original.crop((x,y,x+w,y+h)),caption=f"Row {y}, column {x} · {w} × {h}",width=150)
    right.write(f"Uniform rank **{info['uniform']}** · Adaptive rank **{info['adaptive']}** · "
                f"Numerical rank **{info['available']}**")
    result = pair[0 if focus=="Uniform" else 1]
    for col,key,label in zip(st.columns(2),("ranks","energy"),("Retained rank","Total squared energy")):
        with col:
            st.subheader(label)
            fig = go.Figure(go.Heatmap(z=result.details[key][channel], colorscale="Viridis",
                    hovertemplate="Row %{y} · column %{x}<br>%{z}<extra></extra>"))
            fig.update_yaxes(autorange="reversed")
            show_chart(fig, "Block column","Block row",315,key=f"block_map_{key}")
    st.caption("Energy includes brightness. A bright flat region can have high energy and rank one. "
               "Energy alone does not measure perceptual complexity.")
    for col,key,label in zip(st.columns(2),("ranks","block_sse"),("Retained rank","Squared error")):
        with col:
            _lines([(r.stats["algorithm"].title(),list(range(ny*nx)),
                     np.ravel(r.details[key][channel]).tolist()) for r in pair],"Block index",label)
    st.subheader(f"Singular-value decay · {names[channel]} block {idx}")
    singular = info["singular_values"]
    _lines([("Singular value",list(range(1,len(singular)+1)),singular)],"Component","Singular value")
    for col, key, label in zip(st.columns(3),("energy","discarded","block_sse"),
                               ("Total energy","Discarded energy","Measured squared error")):
        col.metric(label,f"{result.details[key][channel][idx//nx][idx%nx]:,.5g}")
    with st.expander("How the greedy method spends a byte"):
        st.latex(r"A_{b,k}=(U_{b,k}\Sigma_{b,k})V_{b,k}^{\mathsf T},\qquad E_b(k)=\sum_{j>k}\sigma_{b,j}^2")
        st.write("SVD orders rank-one patterns by singular value. Retaining the next direction "
                 "removes its squared singular value from the ideal squared error.")
        st.latex(r"P_b=\frac{\sigma_{b,k+1}^{2}}{(h_b+w_b+1)\cdot \mathrm{bytes\ per\ value}}")
        st.write(f"This block costs ({h} + {w} + 1) × {np.dtype(study.precision).itemsize} "
                 f"= **{info['cost']} bytes** per component.")
        if info["priority"] is None:
            st.write("The adaptive allocation reached this block's rank limit.")
        else:
            st.write(f"Next adaptive priority = {singular[info['adaptive']]:.5g}² / "
                     f"{info['cost']} = **{info['priority']:.5g} squared-error units per byte**.")
        st.write("A priority queue offers one component per channel block. The largest ratio wins. "
                 "The algorithm stops when that component exceeds the remaining budget. "
                 "This heuristic cannot guarantee a global optimum or higher perceptual quality.")


def _curves(study):
    st.header("Quality across budgets")
    st.caption("Measure up to five feasible budgets through the selected ceiling. The block SVDs are reused.")
    if st.button("Measure budget curve"):
        with st.spinner("Reconstructing and scoring both methods at each target…"):
            study.sweep()
    if not study.sweep_rows:
        return
    rows = study.sweep_rows
    for col,key,label in zip(st.columns(3), ("sse","psnr","ssim"), ("Squared error","PSNR (dB)","SSIM")):
        with col:
            series = []
            for method in ("uniform","adaptive"):
                samples = [r for r in rows if r["algorithm"]==method]
                series.append((method.title(),[r["target_bytes"] for r in samples],[r[key] for r in samples]))
            _lines(series,"Total bytes",label)
    st.caption("Only finite scores are plotted. The table includes every measured point.")
    data = pd.DataFrame(rows)
    st.dataframe(data,hide_index=True,width="stretch")
    st.download_button("Download budget CSV",data.to_csv(index=False).encode(),"budget-sweep.csv","text/csv")


def render(lab: Studio) -> None:
    st.write("Compare two ways of sharing space. Uniform gives every block the same detail level. Adaptive gives more space to areas that need it.")
    side, precision, total, low, high, focus = _settings(lab)
    with st.spinner("Preparing block spectra and measuring both reconstructions…"):
        options = dict(total_bytes=total, minimum=low, maximum=high)
        pair = lab.compare_blocks(side,side,precision,**options)
        study = lab.current_blocks()
    for col, frame, label in zip(st.columns(3),(lab.source.frame,pair[0].frame,pair[1].frame),
                                 ("Working image","Uniform","Adaptive")):
        col.image(frame.image(),caption=label,width="stretch")
    if st.checkbox("Swipe against the working image"):
        result = pair[0 if focus=="Uniform" else 1]
        components.html(comparison(lab.source.frame.image(),result.frame.image()),height=540,scrolling=True)
    if st.button("Generate both .vcomp files"):
        with st.spinner("Packing blocks and measuring both files…"):
            pair = lab.compare_blocks(side,side,precision,export=True,**options)
    if pair[1].archive is not None:
        for col, r in zip(st.columns(2),pair):
            s = r.stats
            name = s["algorithm"]
            col.download_button(f"Download {name} .vcomp",r.archive,file_name=f"{name}.vcomp",
                                mime="application/octet-stream",on_click="ignore")
            col.caption(f"{s['vcomp_bytes']:,} B total · {s['index_compressed_bytes']:,} B compressed index · "
                        f"{s['serialization_overhead_bytes']:,} B ZIP and manifest · "
                        f"{s['saved_pct']:.2f}% savings vs upload.")
        st.caption("Negative savings mean the file grew. Reopen either file under Open VectorCompress File.")
    else:
        st.caption("File sizes appear after generation. The numerical target does not cap ZIP size.")
    _summary(pair)
    _inspect(study,pair,focus)
    _curves(study)
