"""Streamlit page functions. A single Studio lives in each user's session."""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from core.controller import Studio
from core.images import read_image,demo

STYLE="""<style>
.block-container{max-width:1240px;padding-top:3.6rem;padding-bottom:4rem}
h1,h2,h3{letter-spacing:-.035em;font-weight:650}
h1{font-size:2.15rem} h2{font-size:1.55rem}
[data-testid="stMetric"]{border:1px solid #dfe4ec;border-radius:12px;padding:14px}
[data-testid="stMetricValue"]{font-size:1.5rem;font-weight:600}
[data-testid="stSidebar"] [role=radiogroup] label{padding:6px 9px;border-radius:9px}
[data-testid="stSidebar"] [role=radiogroup] label:has(input:checked){background:#e5edff;color:#1946ca}
[data-testid="stImage"] img{border-radius:12px}
div.stButton button,div.stDownloadButton button{border-radius:10px;min-height:42px}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:16px}
</style>"""
COLORS=["#2559e8","#ee8f48","#476fb7","#a35eb4"]


def goto(label):
    st.session_state.nav=label


def install(source):
    st.session_state.pop("svd_settings", None)
    for name in ("benchmark_result","quality_sweep"):
        st.session_state.pop(name, None)
    st.session_state.lab=Studio(source)
    st.session_state.revision+=1
    st.rerun()


def show_chart(fig,x="",y="",height=310,key=None):
    fig.update_layout(height=height,margin=dict(l=12,t=18,b=16,r=16),xaxis_title=x,yaxis_title=y,
                      colorway=COLORS,legend=dict(orientation="h"),hovermode="closest",
                      paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig,width="stretch",config={"displaylogo":False},key=key)


def overview(lab):
    st.write("Choose an experiment. You can change settings here without changing your photo in the compressor.")
    left,right=st.columns([1.2,1],gap="large")
    with left:
        st.image(lab.source.frame.image(),width="stretch")
        st.text(lab.source.name)
        st.button("Change lab image",on_click=goto,args=("Image Studio",))
    with right:
        for title,description,tool in (
            ("Adjust detail with SVD","See how many patterns you can remove before the photo looks blurry.","SVD Compression"),
            ("Find shared patterns with PCA","Compare small patches of the image and keep the patterns they have in common.","PCA Analysis"),
            ("Try adaptive compression","Give detailed areas more space than smooth areas, then compare the two pictures.","Adaptive Compression"),
            ("Compare results","Measure how each method changes file size and picture quality.","Quality Comparison")):
            st.button(title,key=tool,on_click=goto,args=(tool,),width="stretch",type="primary" if tool=="SVD Compression" else "secondary")
            st.caption(description)
    if lab.history:
        st.subheader("Recent runs")
        st.dataframe(pd.DataFrame(lab.history[-4:]).drop(columns="parameters"),hide_index=True)
        st.button("Download reports",on_click=goto,args=("Reports",))


def source_controls(key: str) -> None:
    """Use Phase 1 validation and explicit working-copy settings in both views."""
    with st.form(key):
        upload = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"],
                                  help="Still images only, up to 32 MiB.", key=key+"_file")
        c, d = st.columns(2)
        mode = c.selectbox("Processing mode", ["Auto", "Grayscale", "RGB"], key=key+"_mode")
        side = d.selectbox("Longest side", [None, 256, 512, 768, 1024, 1280, 1536, 2048],
                           format_func=lambda x: "Original size" if x is None else f"{x} px",
                           key=key+"_size", help="Larger images are reduced only when requested.")
        load = st.form_submit_button("Load image", type="primary")
        sample = st.form_submit_button("Load sample landscape")
    if not load and not sample:
        return
    if load and upload is None:
        st.warning("Choose a JPG, JPEG, PNG or WebP file first.")
        return
    try:
        data, name = (demo(), "Alpine lake.png") if sample else (upload.getvalue(), upload.name)
        with st.spinner("Checking the image and preparing the working copy..."):
            source = read_image(data, name, mode, side)
    except (ValueError, OSError, MemoryError) as exc:
        st.error(str(exc) or "Unable to load the image. Try a smaller image.")
        return
    current = st.session_state.lab.source
    if (source.name == current.name and source.meta == current.meta
            and np.array_equal(source.frame.pixels, current.frame.pixels)
            and np.array_equal(source.frame.alpha, current.frame.alpha)):
        st.caption("This working copy is already selected.")
        return
    install(source)


def image_studio(lab):
    st.write("The uploaded file stays unchanged. Settings apply to a separate 8-bit working copy.")
    source_controls("source")
    source=lab.source
    left,right=st.columns([1.2,1])
    left.image(source.frame.image(),width="stretch")
    right.text(source.name)
    right.json(source.meta)
    with st.expander("Matrix inspector · first 12 rows and columns"):
        c=st.selectbox("Channel",range(len(source.frame.channels)),format_func=lambda i:source.frame.mode[i])
        st.dataframe(source.frame.channels[c,:12,:12])
    st.button(OPEN_PAGE, on_click=goto, args=(OPEN_PAGE,))
    st.button("Continue to SVD →",on_click=goto,args=("SVD Compression",))


def svd_page(lab: Studio) -> None:
    """Open the PNG-only workspace without creating an archive."""
    from .compression import render
    render(lab)


def adaptive_page(lab):
    from .adaptive_studio import render
    render(lab)


from .archive import OPEN_PAGE, open_archive
from .analysis import pca_page,quality_page,playground,reports_page

from .benchmarking import render as benchmarking_page

PAGES={"Overview":overview,"Image Studio":image_studio,"SVD Compression":svd_page, OPEN_PAGE:open_archive,
       "PCA Analysis":pca_page,"Adaptive Compression":adaptive_page,
       "Quality Comparison":quality_page,"Vector Playground":playground,"Benchmarking":benchmarking_page,"Reports":reports_page}
