"""Shared analysis routes, quality comparison and reports."""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from reports.export import json_report,csv_report,html_report


def pca_page(lab):
    from .pca_studio import render
    render(lab)


def playground(lab):
    from .vector_playground import render
    render(lab)


def quality_page(lab):
    from .studio import show_chart
    st.write("Start with the suggested settings. Compare each copy with the same image and see which one keeps more detail.")
    h,w=lab.source.frame.pixels.shape[:2]
    mx=min(h,w)
    default=sorted({min(mx,i) for i in [2,8,24,48]})
    with st.form("sweep"):
        ranks=st.text_input("SVD ranks · up to six",", ".join(map(str,default)))
        c,d,e=st.columns(3)
        side=c.selectbox("PCA patch side",[4,8,16],index=1)
        k=d.number_input("PCA components (clipped to available)",1,128,8)
        tile=e.selectbox("Tile side",[16,32,64,128],index=1)
        budget=st.number_input("Factor budget for both block methods · bytes",0,56*1024**2,lab.source.frame.pixels.nbytes//2)
        run=st.form_submit_button("Run comparison",type="primary")
    key="quality_sweep"
    if run:
        ks=list(map(int,ranks.replace(","," ").split()))
        if not 1<=len(ks)<=6:
            raise ValueError("Enter one to six ranks.")
        with st.spinner("Rebuilding files and measuring quality…"):
            st.session_state[key]=lab.benchmark(ks,side,k,tile,budget)
    rows=st.session_state.get(key,lab.history)
    if not rows:
        st.info("Run the benchmark to populate the plots.")
        return
    st.caption("Exploratory comparison. Rank settings use unequal storage costs. Use Benchmarking for matched ceilings.")
    if key not in st.session_state:
        st.caption("Showing recent session history with its original precision and settings.")
    else:
        st.caption("Float32 sweep. Exact SVD up to 768 on the short edge, otherwise randomized with cap 384. PCA requires at least two patches. Block ranks are averages. Negative savings mean a larger file.")
    df=pd.DataFrame(rows).drop(columns=["parameters"],errors="ignore")
    st.dataframe(df,hide_index=True,width="stretch")
    metric=st.selectbox("Quality axis",["ssim","psnr","mse"])
    axis=st.radio("Horizontal axis",["vcomp_bytes","rank","factor_bytes"],horizontal=True)
    fig=go.Figure()
    for method,subset in df.groupby("algorithm"):
        sub=subset.sort_values(axis)
        fig.add_scatter(x=sub[axis],y=sub[metric].replace([np.inf],np.nan),mode="lines+markers",name=method)
    show_chart(fig,axis.replace("_"," "),metric.upper())
    st.caption("Infinite PSNR and undefined SSIM are omitted from plots. Run settings remain in the JSON report.")
    st.download_button("Download displayed rows",df.to_csv(index=False),"benchmark.csv","text/csv")


def reports_page(lab):
    if lab.last is None:
        st.info("Choose Adjust detail, Find patterns or Adaptive blocks first. Then come back here to download your results.")
        return
    r=lab.last
    st.write("**Latest reconstruction** · "+r.stats["algorithm"].upper())
    st.caption("After a comparison sweep the final reconstruction is the adaptive result. JSON and CSV include up to 30 recent measurements.")
    a,b,c=st.columns(3)
    a.download_button("HTML report",html_report(lab),"analysis.html","text/html",type="primary")
    b.download_button("JSON analysis",json_report(lab),"analysis.json","application/json")
    c.download_button("CSV measurements",csv_report(lab),"history.csv","text/csv")
    st.image(r.frame.image(),width="stretch")
    st.json(r.meta)
    st.dataframe(pd.DataFrame(lab.history).drop(columns="parameters"),hide_index=True)
