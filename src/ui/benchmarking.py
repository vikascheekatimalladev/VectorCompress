"""Streamlit presentation of live trials and the bundled measurements."""
import csv
import json
import math
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.benchmark_data import SAMPLES, sample_bytes
from core.benchmark_engine import ALGORITHMS, Settings, benchmark, interpret, prepare, compare_content
from reports.export import dumps

STUDY = Path(__file__).resolve().parents[1]/"benchmarks"/"study"
COLORS = {"SVD":"#4367af","Uniform":"#ba601e","Adaptive":"#2559e8"}
FIELDS = {"algorithm":"Method","factor_bytes":"Factors (B)","unused_bytes":"Unspent (B)",
          "mse":"MSE","psnr":"PSNR (dB)","ssim":"SSIM","vcomp_bytes":"File (B)",
          "processing_ms":"Time (ms)","peak_mib":"Peak (MiB)"}


def _live(lab):
    current = "Current working image"
    choice = st.selectbox("Benchmark image",[current,*SAMPLES])
    uploaded = choice == current
    if uploaded:
        src = lab.source
        h,w = src.frame.pixels.shape[:2]
        st.text(f"{src.name}   ·   {w} × {h}   ·   {src.frame.mode}")
        st.caption("Use Image Studio to upload or resize. This trial reuses the working pixels. "
                   "Input decoding and preprocessing are unavailable for this already loaded copy.")
    else:
        st.caption(SAMPLES[choice][1])
    with st.form("benchmark_settings"):
        if uploaded:
            category = st.selectbox("Content category",["Upload"]+sorted({s[0] for s in SAMPLES.values()}))
        else:
            category = SAMPLES[choice][0]
            a,b = st.columns(2)
            w = a.number_input("Width (px)",16,1024,384)
            h = b.number_input("Height (px)",16,1024,256)
        methods = st.multiselect("Compression methods",ALGORITHMS,default=ALGORITHMS)
        a,b = st.columns(2)
        percents = a.text_input("Ceilings (% of working bytes)", "5, 10, 20, 30, 40"
                                if not uploaded or src.frame.alpha is None else "50, 75, 100")
        factors = b.text_input("Additional factor ceilings (bytes)", "",placeholder="55584")
        st.caption("Enter comma-separated values in either field. Percentages reserve the full alpha plane first. "
                   "Explicit factor bytes exclude alpha. Use up to ten ceilings.")
        a,b,c = st.columns(3)
        height = a.number_input("Block height",1,128,64)
        width = b.number_input("Block width",1,128,128)
        cap = c.number_input("Maximum retained rank",1,2048,64)
        precision = a.selectbox("Factor precision",["float32","float64"])
        solver = b.selectbox("Full-image SVD",["Exact","Randomized"],index=int(min(h,w)>1280))
        repeats = c.number_input("Timed repetitions",1,10,3)
        st.caption("Blocks always use exact SVD. Randomized global SVD uses seed 23 and at most 384 directions. "
                   "The rank limit applies separately to each channel or block.")
        a,b,c = st.columns(3)
        pca = a.checkbox("Separate PCA trial",True)
        patch = b.selectbox("Patch side",[2,4,8,16,32],index=2)
        pcs = c.number_input("PCA components",0,3072,8)
        start = st.form_submit_button("Run benchmark",type="primary")
    if start:
        st.session_state.pop("benchmark_result",None)
        try:
            pct = tuple(float(x) for x in percents.replace(","," ").split())
            limits = tuple(int(x) for x in factors.replace(","," ").split())
        except ValueError:
            st.error("Use numbers for percentages and whole numbers for factor bytes.")
            return
        config = Settings(pct,limits,tuple(methods),precision,solver,height,width,cap,repeats,patch,pcs,pca)
        prep = None
        if not uploaded:
            src,prep = prepare(sample_bytes(choice,w,h),choice+".png",repeats)
        bar = st.progress(0,text="Warming up the first configuration…")
        try:
            result = benchmark(src,config,category,preparation=prep,
                       progress=lambda i,n:bar.progress(i/n,text=f"Measured {i} of {n} configurations"))
            st.session_state.benchmark_result = (choice,result)
        finally:
            bar.empty()
    prior = st.session_state.get("benchmark_result")
    if prior and prior[0]==choice:
        st.caption("Last completed run for this selection. Submit again to apply edited settings.")
        return prior[1]
    st.info("Run the selected methods or open the recorded study to explore the supplied measurements.")


def _line(rows,x,y,xlabel,ylabel,key):
    fig = go.Figure()
    for method in ALGORITHMS:
        data = sorted((r for r in rows if r["algorithm"]==method),key=lambda r:r[x])
        if not data:
            continue
        fig.add_scatter(name=method,x=[r[x] for r in data],
                        y=[r[y] if r[y] is not None and math.isfinite(r[y]) else None for r in data],
                        mode="markers" if x=="vcomp_bytes" else "lines+markers",
                        line=dict(color=COLORS[method],width=2.5),marker=dict(size=8),
                        customdata=[[r["factor_bytes"],r["budget_bytes"]] for r in data],
                        hovertemplate="%{y:,.4g} · %{customdata[0]:,} / %{customdata[1]:,} factor B")
    _show(fig,xlabel,ylabel,key)


def _show(fig,xlabel,ylabel,key):
    fig.update_layout(height=320,margin=dict(l=12,r=15,t=10,b=10),xaxis_title=xlabel,
                      yaxis_title=ylabel,legend=dict(orientation="h",y=1.04,yanchor="bottom"),
                      font=dict(family="Arial",color="#254649"),paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="#f2f6f5",hovermode="closest")
    st.plotly_chart(fig,width="stretch",theme=None,config={"displaylogo":False},key=key)


def _selection(result,rows):
    budgets = sorted({r["budget_bytes"] for r in rows})
    pct = {r["budget_bytes"]:r["ceiling_pct"] for r in rows}
    initial = min(range(len(budgets)),key=lambda i:abs(pct[budgets[i]]-20))
    budget = st.selectbox("Factor ceiling",budgets,index=initial,
                          format_func=lambda b:f"{b:,} B   ·   {pct[b]:.2f}% including alpha")
    focus = [r for r in rows if r["budget_bytes"]==budget]
    table = pd.DataFrame(focus)[list(FIELDS)].rename(columns=FIELDS)
    st.dataframe(table,hide_index=True,width="stretch",
                 column_config={k:st.column_config.NumberColumn(format=fmt) for k,fmt in
                                (("MSE","%.3f"),("PSNR (dB)","%.2f"),("SSIM","%.4f"),
                                 ("Time (ms)","%.2f"),("Peak (MiB)","%.2f"))})
    st.write(interpret(focus))
    if any(r["factor_bytes"]==0 for r in focus):
        st.warning("A zero-rank allocation reconstructs black colour planes. Its small archive carries no colour detail.")
    st.caption("The same ceiling can buy different numbers of components. Unspent bytes reflect discrete costs, "
               "numerical rank or the chosen cap. File size includes the complete ZIP.")
    return budget


def _display(result, recorded=False):
    source,cfg = result["source"],result["settings"]
    rows = result["rows"]
    st.subheader(source["image"].replace("$",r"\$"))
    st.caption(f"{source['category']}  ·  {source['width']} × {source['height']} {source['mode']}  ·  "
               f"{cfg['precision']}  ·  {cfg['solver']} global SVD  ·  {cfg['block_h']} × {cfg['block_w']} blocks  ·  "
               f"rank cap {cfg['max_rank']}  ·  median of {cfg['repeats']} after one warm-up")
    for skipped in result["skipped"]:
        st.warning(f"{skipped['algorithm']} at {skipped['budget_bytes']:,} B. {skipped['status']}.")
    if rows:
        budget = _selection(result,rows)
        if recorded and (STUDY/"compression.csv").exists():
            with (STUDY/"compression.csv").open(encoding="utf8") as f:
                st.caption(compare_content(csv.DictReader(f),budget))
        quality,cost,detail = st.tabs(["Image quality","Time and memory","Block ranks and PCA"])
        with quality:
            a,b = st.columns(2)
            for i,(y,label) in enumerate([("mse","MSE"),("psnr","PSNR (dB)"),("ssim","SSIM")]):
                with (a,b)[i%2]:
                    _line(rows,"budget_bytes",y,"Factor ceiling (B)",label,"bench_"+y)
            with b:
                _line(rows,"vcomp_bytes","ssim","Actual .vcomp (B)","SSIM","bench_rate")
            st.caption("Hover to see the factors used and the ceiling. Plots omit infinite PSNR and undefined SSIM.")
        with cost:
            a,b = st.columns(2)
            with a:
                _line(rows,"budget_bytes","processing_ms","Factor ceiling (B)","Round trip (ms)","bench_ms")
            with b:
                _line(rows,"budget_bytes","peak_mib","Factor ceiling (B)","Peak (MiB)","bench_mem")
            st.caption(rows[0]["memory_kind"]+". Process memory includes earlier allocations and other app activity. "
                       "The timed round trip covers fitting, allocation, writing, loading and reconstruction. "
                       "Scoring and input preparation are outside the interval.")
        with detail:
            a,b = st.columns(2)
            grid = result["heatmaps"].get(str(budget))
            with a:
                if grid is not None:
                    st.write("**Adaptive rank averaged across channels**")
                    fig = go.Figure(go.Heatmap(z=grid,colorscale="Teal",colorbar=dict(title="Rank")))
                    fig.update_yaxes(autorange="reversed")
                    _show(fig,"Block column","Block row","bench_map")
                else:
                    st.info("Include Adaptive to view the rank map.")
            with b:
                if result["pca"] and result["pca"]["rank"]:
                    st.write("**Cumulative explained variance**")
                    curve = result["cumulative"]
                    fig = go.Figure(go.Scatter(x=list(range(1,len(curve)+1)),y=curve,
                                               line=dict(color="#2559e8")))
                    fig.update_yaxes(tickformat=".0%")
                    fig.add_vline(x=result["pca"]["components"],line_dash="dot")
                    _show(fig,"Components","Variance share","bench_pc")
                elif result["pca"]:
                    st.info("Identical patches have no variance to explain.")
                else:
                    st.info("Include a feasible PCA trial to see the variance curve.")
    if result["pca_note"]:
        st.warning("PCA skipped. "+result["pca_note"])
    if result["pca"]:
        st.subheader("Patch PCA")
        st.caption("Separate dimensionality-reduction trial. The requested component count is clipped to numerical rank.")
        st.dataframe(pd.DataFrame([result["pca"]])[["patch_h","patch_w","patches","features","components",
                    "explained_fraction","mse","psnr","ssim","processing_ms"]],hide_index=True,width="stretch")
    with st.expander("All measurements and computing environment"):
        if rows:
            st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
        st.json({key:result[key] for key in ("settings","preparation","environment")})
    a,b = st.columns(2)
    if rows:
        a.download_button("Compression CSV",pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),
                          "compression.csv","text/csv",on_click="ignore")
    b.download_button("Full results JSON",dumps(result).encode(),"measurements.json","application/json",
                      on_click="ignore")


def render(lab):
    st.write("Compare pictures at the same size limit. View a previous test or run one on this device.")
    mode = st.radio("Study",["Recorded study","New benchmark"],horizontal=True,label_visibility="collapsed",
                    index=0 if (STUDY/"environment.json").exists() else 1)
    if mode=="Recorded study":
        a,b = st.columns([2,1])
        with a:
            name = st.selectbox("Recorded image",list(SAMPLES))
            st.caption(SAMPLES[name][1])
            st.caption("These results come from the bundled study. Choose New benchmark to measure this computer or the current upload.")
        file = STUDY/"detail"/(name+".json")
        if not file.is_file():
            st.info("The recorded study is missing. Run a new benchmark or generate the study with benchmark.py.")
            return
        b.image(str(STUDY/"images"/(name+".png")),width=210)
        result = json.loads(file.read_text(encoding="utf8"))
    else:
        result = _live(lab)
    if result:
        _display(result,mode=="Recorded study")
