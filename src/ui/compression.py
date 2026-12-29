"""Streamlit presentation for the session-local, interactive SVD workspace."""
from html import escape
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from core.compression_studio import MAX_TRIALS, RankStudy, default_rank, rank_limits
from core.controller import Studio
from core.svd_engine import PRECISIONS
from visualization.previews import comparison
from .studio import source_controls
from .archive import export_section

STYLE = """
<style>
.vc-source{display:flex;gap:14px 28px;align-items:center;flex-wrap:wrap;padding:16px 20px;
  border-radius:13px;background:#192c52;color:#f6fffc;border:1px solid #104144}
.vc-source div:first-child{flex:1;min-width:170px;overflow-wrap:anywhere}
.vc-source small,.vc-preview small{display:block;font:600 10px/1.7 ui-monospace,monospace;
  text-transform:uppercase;letter-spacing:.1em;color:#bdceff}
.vc-source b{font-size:15px;font-weight:580;font-variant-numeric:tabular-nums}
.vc-preview{display:flex;justify-content:space-between;gap:6px;align-items:center;
  font-weight:600;color:#163438;padding:2px 0 8px}
.vc-preview small{color:#245ee8}
.vc-note{border-left:3px solid #118576;padding:9px 15px;background:#edf3ff;
  border-radius:0 8px 8px 0;font-size:.94rem;color:#234744}
[data-testid="stMetricValue"]{font-variant-numeric:tabular-nums;font-size:clamp(1.08rem,2vw,1.48rem)}
@media(max-width:640px){.vc-source{gap:10px 20px}.vc-source div:first-child{flex-basis:100%}}
</style>
"""


def _size(count: int) -> str:
    if count >= 2**20:
        return f"{count/2**20:.2f} MiB"
    if count >= 1024:
        return f"{count/1024:.1f} KiB"
    return f"{count:,} B"


def _source(lab: Studio) -> None:
    source = lab.source
    meta = source.meta
    frame = source.frame
    h, w = frame.pixels.shape[:2]
    fields = [
        ("Source", source.name), ("Upload", f"{meta['format']} · {meta['mode']}"),
        ("Original", f"{meta['width']:,} × {meta['height']:,}"),
        ("File size", _size(meta["file_bytes"])), ("Working copy", f"{w:,} × {h:,} · {frame.mode}"),
        ("Decoded memory", _size(frame.nbytes)),
    ]
    items = "".join(f"<div><small>{label}</small><b>{escape(value)}</b></div>" for label, value in fields)
    st.markdown(f'<div class="vc-source">{items}</div>', unsafe_allow_html=True)
    with st.expander("Upload or change image  ·  JPG, JPEG, PNG, WebP"):
        st.caption("Choose the colour mode and an optional resize limit, then load the image. "
                   "The original file stays unchanged. Maximum upload size is 32 MiB.")
        source_controls("svd_upload")
    if meta["resized"] or frame.mode != meta["mode"] or meta["exif_orientation"] != 1:
        st.caption("Both previews and all measurements use the same oriented, preprocessed working copy.")


def _sync_rank(changed: str, other: str) -> None:
    """Update the other widget before Streamlit runs the next script pass."""
    value = st.session_state[changed]
    st.session_state[other] = value
    st.session_state.svd_settings["rank"] = value


def _controls(lab: Studio) -> tuple[str, int, str, int]:
    bound, cap_limit = rank_limits(lab.source.frame)
    state = st.session_state
    settings = state.setdefault("svd_settings", {})
    prefix = f"vc_{state.revision}_"
    methods = ["Exact", "Randomized"] if bound <= 1280 else ["Randomized"]
    with st.container(border=True):
        left, middle, right = st.columns([1.25, 1, 1])
        method_key = prefix + "method"
        state.setdefault(method_key, settings.get("method", "Randomized" if bound > 768 else "Exact"))
        method = left.selectbox("SVD method", methods, key=method_key,
                                help="Exact computes every singular value. Randomized estimates a leading subset.")
        precision_key = prefix + "precision"
        state.setdefault(precision_key, settings.get("precision", "float32"))
        precision = middle.selectbox("Number precision", PRECISIONS, key=precision_key,
                                     help="The chosen precision is used for reconstruction, byte estimates and .vcomp export.")
        cap = cap_limit
        if method == "Randomized" and cap_limit > 1:
            cap_key = prefix + "cap"
            state.setdefault(cap_key, settings.get("cap", min(128, cap_limit)))
            cap = int(right.number_input("Computed components", 1, cap_limit, step=1, key=cap_key,
                                         help="Changing this limit recomputes the randomized basis."))
            settings["cap"] = cap
        else:
            right.metric("Maximum rank", f"{bound:,}")
        limit = bound if method == "Exact" else cap
        k = min(settings.get("rank", default_rank(limit)), limit)
        if limit == 1:
            k = 1
            st.caption("This selection has one available component per channel.")
        else:
            slide, field = st.columns([4, 1])
            slider_key = prefix + f"slider_{limit}"
            number_key = prefix + f"number_{limit}"
            state.setdefault(slider_key, k)
            state.setdefault(number_key, k)
            k = slide.slider("Detail to keep (rank)", 1, limit, step=1, key=slider_key,
                             on_change=_sync_rank, args=(slider_key, number_key))
            field.number_input("Rank k", 1, limit, step=1, key=number_key,
                               on_change=_sync_rank, args=(number_key, slider_key))
        settings.update(method=method, precision=precision, rank=k)
        if method == "Randomized":
            st.caption(f"Geometric maximum {bound:,} per channel · slider limited to {limit:,} computed directions. "
                       "Exact SVD is available up to a shorter side of 1,280 pixels.")
        else:
            st.caption(f"The maximum detail level for this image is {bound:,}.")
    return method, cap, precision, k


def _psnr(value: float) -> str:
    return "∞" if math.isinf(value) else f"{value:.2f} dB"


def _ssim(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.5f}"


def _previews(lab: Studio, result) -> None:
    stats = result.stats
    k = stats["rank"]
    a, b, c, d = st.columns(4)
    a.metric("MSE", f"{stats['mse']:,.3f}", help="Lower means smaller squared pixel errors.")
    b.metric("PSNR", _psnr(stats["psnr"]), help="An exact pixel match has infinite PSNR.")
    c.metric("SSIM", _ssim(stats["ssim"]), help="Structural agreement in local windows. Maximum 1.")
    d.metric("Energy retained", f"{stats['energy_fraction']:.3%}", help="Fraction of squared Frobenius energy.")
    source = lab.source.frame
    left, right = st.columns([2.4, 1])
    view = left.radio("Inspect the image", ["Side by side", "Swipe & zoom"], key="svd_view",
                      horizontal=True, label_visibility="collapsed")
    right.download_button("Download PNG", result.png, file_name=f"reconstructed-k{k}.png",
                          mime="image/png", type="primary", width="stretch", on_click="ignore")
    if view == "Side by side":
        for col, image, label, note in zip(st.columns(2), (source, result.frame),
                                           ("Original", "Reconstruction"), ("Working copy", f"Rank {k}")):
            with col:
                st.markdown(f'<div class="vc-preview">{label}<small>{note}</small></div>', unsafe_allow_html=True)
                st.image(image.image(), output_format="PNG", width="stretch")
    else:
        components.html(comparison(source.image(), result.frame.image()), height=540, scrolling=True)
    st.caption("Scores use 8-bit colour samples. Alpha is preserved separately. "
               "The PNG is a rendered image and may exceed the uploaded file size.")
    if stats["ssim"] is None:
        st.caption("SSIM requires at least three rows and three columns.")
    if stats["total_energy"] == 0:
        st.info("Every channel is zero. The reconstruction loses no energy, shown here as 100% retained.")


def _storage(stats: dict) -> None:
    with st.container(border=True):
        st.subheader("Theoretical matrix-factor storage")
        a, b, c, d = st.columns(4)
        a.metric("Original values", f"{stats['original_values']:,}")
        b.metric("Factor values", f"{stats['factor_values']:,}")
        c.metric("Value reduction", f"{stats['theoretical_savings']:.2f}%")
        d.metric("Value ratio", f"{stats['theoretical_ratio']:.3f}×")
        st.latex(r"N_{\mathrm{pixels}}=cmn,\qquad N_{\mathrm{factors}}=ck(m+n+1)")
        alpha = f" plus {stats['alpha_bytes']:,} unchanged alpha bytes" if stats["alpha_bytes"] else ""
        st.write(f"**{stats['factor_bytes']:,} factor bytes** at {stats['precision']}{alpha}. "
                 f"Estimated total **{_size(stats['estimated_bytes'])}** compared with "
                 f"{_size(stats['pixel_bytes'])} of decoded pixels. "
                 f"Byte reduction **{stats['estimated_savings']:.2f}%**.")
        st.caption("Value ratio divides original by retained values. Negative reduction indicates growth. "
                   "Byte estimates account for precision and exclude file encoding and metadata.")
def _chart(fig: go.Figure, x: str, y: str, key: str, height: int = 290) -> None:
    fig.update_layout(height=height, margin=dict(l=14, t=26, b=10, r=24),
                      xaxis_title=x, yaxis_title=y, hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#284544", size=12))
    fig.update_yaxes(gridcolor="#dfebe7", zerolinecolor="#bfd2cd")
    fig.update_xaxes(showgrid=False)
    st.plotly_chart(fig, width="stretch", key=key, theme=None,
                    config={"displaylogo": False, "scrollZoom": False})


def _math(study: RankStudy, stats: dict) -> None:
    st.header("How SVD works")
    m, n = study.source.frame.pixels.shape[:2]
    k = stats["rank"]
    st.latex(r"A=U\Sigma V^{\mathsf T},\qquad A_k=U_k\Sigma_k V_k^{\mathsf T}")
    st.write("Each column of **U** describes a vertical pattern. Each row of **Vᵀ** describes a "
             "horizontal pattern. **Σ** weights the pattern pairs by their singular values. "
             "Increasing **k** adds finer patterns to the reconstruction.")
    st.markdown(f'<div class="vc-note"><b>{m:,} rows × {n:,} columns</b> per matrix · '
                f'{len(study.names)} channel(s) · k = {k:,} · {stats["components"]:,} retained components in total</div>',
                unsafe_allow_html=True)
    partial = study.summary["partial"]
    label = "Resolved rank" if partial else "Numerical matrix rank"
    if partial:
        st.info("The randomized spectrum gives the rank resolved within its sampled subspace. "
                "The full numerical rank requires an exact decomposition. Energy uses the entire input.")
    rows = study.channel_details(k)
    table = pd.DataFrame([{"Channel": x["channel"], label: x["rank"],
                           "Cutoff": f'{x["tolerance"]:.3e}', "Total energy": f'{x["total"]:,.3f}',
                           "Retained": f'{x["retained"]:,.3f}', "Discarded": f'{x["discarded"]:,.3f}'}
                          for x in rows])
    st.dataframe(table, width="stretch", hide_index=True)
    st.subheader("Singular value decay")
    fig = go.Figure()
    x = list(range(1, study.limit + 1))
    for name, values, color in zip(study.names, study.values, ["#077568", "#d47334", "#4267b1"]):
        fig.add_scatter(x=x, y=values.tolist(), name=name, mode="lines+markers",
                        line=dict(color=color, width=2), marker=dict(size=4),
                        hovertemplate="%{y:,.5g}<extra></extra>")
    fig.add_vrect(x0=0.5, x1=k+0.5, fillcolor="#0d876c", opacity=0.07, line_width=0)
    fig.add_vline(x=k, line_color="#0e514b", line_dash="dot")
    _chart(fig, "Component index", "Singular value", "svd_spectrum", 340)
    st.caption(f"The shaded prefix retains the first {k} values of each spectrum. "
               f"Decomposition took {study.spec.seconds * 1000:,.1f} ms and is reused across ranks.")
    with st.expander(f"Inspect {k} selected singular values per channel"):
        values = {"Component": list(range(1, k+1))}
        values.update({name: series[:k] for name, series in zip(study.names, study.values)})
        st.dataframe(pd.DataFrame(values), hide_index=True, width="stretch", height=240)
        st.caption("Leading left singular vectors · first channel · up to 12 rows and 5 vectors")
        st.dataframe(study.spec.triples[0][0][:12, :min(k, 5)])
    st.latex(r"E_k=\frac{\sum_c\sum_{i=1}^k\sigma_{c,i}^2}{\sum_c\lVert A_c\rVert_F^2}")
    st.write(f"Across channels, **{stats['retained_energy']:,.2f}** of **{stats['total_energy']:,.2f}** "
             f"squared energy units are retained. The discarded energy is **{stats['discarded_energy']:,.2f}**.")
    st.caption("For exact SVD the denominator equals the sum of all squared singular values. "
               "Energy measures numerical content before rounding. Small discarded patterns can still "
               "affect text or texture, so check the preview and SSIM as well.")


def _experiments(study: RankStudy, precision: str, k: int) -> None:
    st.header("Compare retained ranks")
    st.caption(f"Choose up to {MAX_TRIALS} ranks from the same {study.spec.method.lower()} decomposition. "
               "The comparison keeps your preview at the selected rank.")
    state = st.session_state
    settings = state.svd_settings
    signature = (study.spec.method, study.limit, precision)
    key = f"trials_{state.revision}_{study.limit}"
    defaults = sorted({min(v, study.limit) for v in [5, 10, 20, 50, 100]})
    with st.form("rank_comparison"):
        state.setdefault(key, settings.get("ranks", {}).get(study.limit, defaults))
        selection = st.multiselect("Ranks to compare", list(range(1, study.limit+1)),
                                   max_selections=MAX_TRIALS, key=key)
        run = st.form_submit_button("Compare ranks", type="primary")
    if run:
        if not selection:
            st.warning("Select at least one rank.")
            return
        settings.setdefault("ranks", {})[study.limit] = list(selection)
        with st.spinner("Reconstructing the selected ranks and measuring quality..."):
            settings["comparison"] = (signature, study.compare(selection, precision))
    result = settings.get("comparison")
    if not result or result[0] != signature:
        return
    rows = result[1]
    frame = pd.DataFrame([{"Retained rank": r["rank"], "MSE": r["mse"], "PSNR": _psnr(r["psnr"]),
                           "SSIM": _ssim(r["ssim"]), "Retained energy": f"{r['energy_fraction']:.4%}",
                           "Factor bytes": r["factor_bytes"], "Value reduction": f"{r['theoretical_savings']:.2f}%"}
                          for r in rows])
    st.dataframe(frame, hide_index=True, width="stretch")
    st.download_button("Download comparison CSV", frame.to_csv(index=False).encode("utf-8-sig"),
                       "rank-comparison.csv", "text/csv", on_click="ignore")
    metrics = [("mse", "Mean squared error", 1), ("psnr", "PSNR (dB)", 1),
               ("ssim", "Structural similarity", 1), ("energy_fraction", "Retained energy (%)", 100),
               ("factor_bytes", "Theoretical factor storage (KiB)", 1/1024)]
    for i, (metric, title, factor) in enumerate(metrics):
        if i % 2 == 0:
            slots = st.columns(2) if i < 4 else (st.container(),)
        with slots[i % 2]:
            st.markdown(f"**{title}**")
            values = [float(row[metric])*factor if row[metric] is not None and math.isfinite(row[metric])
                      else None for row in rows]
            fig = go.Figure()
            fig.add_scatter(x=[r["rank"] for r in rows], y=values, mode="lines+markers",
                            line=dict(color="#077568", width=2.4), marker=dict(size=8),
                            hovertemplate="%{y:,.6g}<extra></extra>", showlegend=False)
            if k <= max(r["rank"] for r in rows) and k >= min(r["rank"] for r in rows):
                fig.add_vline(x=k, line_dash="dot", line_color="#c77c48")
            if all(v is None for v in values):
                fig.add_annotation(text="All selected images match exactly" if metric == "psnr"
                                   else "SSIM needs dimensions of at least 3 × 3",
                                   x=.5, y=.5, xref="paper", yref="paper", showarrow=False)
            _chart(fig, "Retained rank", title, "trials_" + metric, 245)
    st.caption("The dotted line marks the current rank when it falls in the plotted range. "
               "Infinite PSNR and unavailable SSIM are listed in the table and omitted from the curves.")


def render(lab: Studio) -> None:
    """Render the interactive studio with one session-scoped, bounded cache."""
    st.markdown(STYLE, unsafe_allow_html=True)
    _source(lab)
    method, cap, precision, k = _controls(lab)
    with st.spinner("Preparing the channel decomposition..."):
        study = lab.rank_study(method, cap)
    with st.spinner("Reconstructing pixels and evaluating quality..."):
        result = lab.preview_svd(k, method, cap, precision)
    _previews(lab, result)
    _storage(result.stats)
    export_section(lab)
    _math(study, result.stats)
    with st.expander("Inspect fine edges · optional OpenCV"):
        if st.checkbox("Show Canny edge maps"):
            try:
                import cv2
            except ImportError:
                st.info("Install opencv-python-headless for this optional inspection.")
            else:
                for col, frame, label in zip(st.columns(2), (lab.source.frame, result.frame),
                                             ("Original", "Reconstruction")):
                    gray = np.asarray(frame.image().convert("L"))
                    col.image(cv2.Canny(gray, 70, 140), caption=label, width="stretch")
    st.divider()
    _experiments(study, precision, k)
