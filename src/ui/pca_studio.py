"""Live PCA diagnostics for centred, joint-colour patch observations."""
from importlib.util import find_spec

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.controller import Studio
from core.patch_extractor import patch_sizes
from core.pca_studio import score_sample
from visualization.previews import principal_image
from .compression import _source, _psnr, _ssim
from .studio import show_chart


def _diagnostics(fit, k: int, target: int, percent: int):
    st.header("What the components explain")
    ids = np.arange(1,fit.rank+1)
    axes = [("Scree plot",fit.explained_variance[:fit.rank],"Sample variance"),
            ("Cumulative explained variance",100*fit.cumulative[:fit.rank],"Variance (%)"),
            ("Component importance",100*fit.ratios[:fit.rank],"Individual share (%)"),
            ("Reconstruction error",fit.error_curve[:fit.rank+1],"Patch MSE")]
    for i,(name,y,label) in enumerate(axes):
        if i%2==0:
            columns = st.columns(2)
        with columns[i%2]:
            st.subheader(name)
            fig = go.Figure()
            if i == 2:
                fig.add_bar(x=ids,y=y,marker_color=["#2559e8" if j<=k else "#a5bab8" for j in ids])
            else:
                fig.add_scatter(x=np.arange(fit.rank+1) if i==3 else ids,y=y,
                                mode="lines+markers" if len(y)<40 else "lines")
            fig.add_vline(x=k,line_dash="dot",line_color="#bf602b")
            if i==1:
                fig.add_hline(y=percent,line_dash="dash",line_color="#53739d")
            show_chart(fig,"Component count" if i in (1,3) else "Component",label,280,key=f"pca_plot_{i}")
    st.caption(f"The orange marker shows k = {k}. The {percent}% threshold first occurs at "
               f"k = {target}. The error curve uses discarded singular values and includes padding. "
               "The image MSE above uses cropped, rounded samples. Variance does not measure visual importance.")
    frame = pd.DataFrame({"PC":ids,"Variance":fit.explained_variance[:fit.rank],
                          "Share (%)":100*fit.ratios[:fit.rank],
                          "Cumulative (%)":100*fit.cumulative[:fit.rank],
                          "Patch MSE":fit.error_curve[1:fit.rank+1]})
    with st.expander("Component measurements"):
        st.dataframe(frame,hide_index=True,width="stretch")
        st.download_button("Download variance CSV",frame.to_csv(index=False).encode(),
                           "patch-variance.csv","text/csv")


def _loadings(study):
    fit = study.fit
    st.header("Principal directions")
    count = min(fit.rank,6)
    for i,col in enumerate(st.columns(count)):
        col.image(principal_image(fit.axes[i],study.side),width="stretch")
        col.write(f"**PC {i+1} · {fit.ratios[i]:.2%}**")
        col.caption(f"Variance {fit.explained_variance[i]:,.4g}")
    st.caption("Mid-grey means zero. Lighter and darker values indicate opposite signs in each channel. "
               "Only the display is normalized. A component and its negative define the same axis.")
    with st.expander("Inspect unscaled component weights"):
        which = st.selectbox("Component",list(range(1,count+1)))
        grid = study.data.grid
        weights = fit.axes[which-1].reshape(grid.channels,grid.side,grid.side)
        for i,col in enumerate(st.columns(grid.channels)):
            col.write(["Red","Green","Blue"][i] if grid.channels==3 else "Grayscale")
            col.dataframe(weights[i],width="stretch")
    if fit.rank < 2:
        st.info("The centred matrix has rank one. Only one score axis is meaningful.")
        return
    st.header("Patch scores")
    ids, z = score_sample(study)
    st.caption(f"Each point represents a patch. Showing {len(ids):,} of {len(fit.scores):,} "
               "observations in row-major order. These coordinates use the fitted axes before truncation.")
    panels = st.columns(2 if fit.rank>=3 else 1)
    grid = study.data.grid
    labels = [f"Patch {i} · row {i//grid.columns*grid.side}, column {i%grid.columns*grid.side}" for i in ids]
    with panels[0]:
        fig = go.Figure(go.Scattergl(x=z[:,0],y=z[:,1],mode="markers",text=labels,
                        marker=dict(size=5,opacity=.6,color=ids,colorscale="Teal")))
        show_chart(fig,"PC 1","PC 2",380,key="scores_2d")
    if fit.rank>=3:
        with panels[1]:
            fig = go.Figure(go.Scatter3d(x=z[:,0],y=z[:,1],z=z[:,2],mode="markers",text=labels,
                            marker=dict(size=3,opacity=.7,color=ids,colorscale="Teal")))
            fig.update_layout(height=380,margin=dict(l=0,r=0,t=10,b=0),
                              scene=dict(xaxis_title="PC 1",yaxis_title="PC 2",zaxis_title="PC 3",
                                         aspectmode="data"))
            st.plotly_chart(fig,width="stretch",key="scores_3d")


def render(lab: Studio) -> None:
    st.write("Learn recurring patterns across image patches, then see what survives projection onto fewer axes.")
    _source(lab)
    sizes = patch_sizes(lab.source.frame)
    if not sizes:
        st.info("PCA needs at least two patches. Try a larger image for a single pixel, "
                "or an explicit resize for a dataset above the memory limits.")
        return
    with st.container(border=True):
        a,b,c = st.columns(3)
        side = a.selectbox("Square size (pixels)",sizes,index=min(range(len(sizes)),key=lambda i:abs(sizes[i]-8)))
        solvers = ["SVD"]+(["scikit-learn"] if find_spec("sklearn") else [])
        solver = b.selectbox("PCA solver",solvers)
        precision = c.selectbox("Projection precision",["float64","float32"])
        if len(solvers)==1:
            st.caption("NumPy SVD is available. Install scikit-learn to compare the second solver.")
        with st.spinner("Centering features and fitting patch directions…"):
            study = lab.patch_study(side,solver)
        grid,fit = study.data.grid,study.fit
        st.write(f"**{grid.count:,} observations × {grid.features:,} features** · "
                 f"{grid.rows} × {grid.columns} grid · Centred rank **{fit.rank}** · Bound **{fit.bound}**")
        st.caption("Each row contains every colour channel in one patch. Padding reflects the right and "
                   "bottom boundaries. Alpha is kept separately. Sizes giving fewer than two patches are hidden.")
        k = 0
        if fit.rank:
            a,b = st.columns(2)
            mode = a.radio("Component selection",["Manual","Variance target"],horizontal=True)
            percent = b.slider("Target explained variance (%)",1,100,95)
            target = fit.select_target(percent/100)
            if target is None:
                st.warning("The target exceeds the variance supported at the current numerical cutoff.")
                target = fit.rank
            if mode=="Manual":
                k = st.slider("Patterns to keep",0,fit.rank,min(8,fit.rank),
                              key=f"pca_k_{st.session_state.revision}_{side}_{fit.rank}")
            else:
                k = target
            st.caption(f"Smallest count for {percent}% variance · {target} components")
        else:
            st.info("All patches are identical. The mean alone reconstructs them. "
                    "There is no variance to explain and no identifiable axis.")
    r = lab.preview_pca(k,side,solver,precision)
    s = r.stats
    a,b,c,d = st.columns(4)
    a.metric(f"Variance · k = {k}",f"{s['retained_variance']:.3%}" if fit.rank else "Undefined")
    b.metric("Image MSE",f"{s['mse']:,.4g}")
    c.metric("PSNR",_psnr(s["psnr"]))
    d.metric("SSIM",_ssim(s["ssim"]))
    left,right = st.columns(2)
    left.image(lab.source.frame.image(),caption="Working image",width="stretch")
    right.image(r.frame.image(),caption=f"Reconstruction · {k} components",width="stretch")
    left.download_button("Download PNG",r.png,"pca-reconstruction.png","image/png",
                         on_click="ignore",type="primary")
    if r.exportable:
        if right.button("Prepare compatible .vcomp"):
            lab.export_pca()
        if r.archive is not None:
            right.download_button(f"Download v1 .vcomp · {len(r.archive):,} B",r.archive,
                                  "patches.vcomp","application/octet-stream",on_click="ignore")
    else:
        right.caption("PNG only for this selection. Existing v1 archives support sides 2–16 and 1–128 PCs.")
    if fit.rank:
        _diagnostics(fit,k,target,percent)
        _loadings(study)
    with st.expander("The mathematics behind patch PCA"):
        st.latex(r"X_c=X-\mathbf{1}\mu^\mathsf T=U\Sigma V^\mathsf T,\quad r\leq\min(n-1,p)")
        st.latex(r"Z=X_c V_k^\mathsf T,\quad \hat X=ZV_k+\mathbf{1}\mu^\mathsf T,\quad "
                 r"\lambda_i=\sigma_i^2/(n-1)")
        st.write(f"Here the rows of Vₖ are the first {k} right singular directions. "
                 f"The numerical rank counts singular values above {fit.tolerance:.4g}. "
                 "Centering subtracts a separate mean for each feature without standardizing its scale. "
                 "Whole-image SVD decomposes each uncentered channel. Patch PCA shares one feature basis "
                 "across observations and can capture colour relationships. File sizes depend on the data and encoding.")
