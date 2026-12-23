from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from tde_lib import estimate

ROOT = Path(__file__).parent
SNAP = ROOT / "results_snapshot"

st.set_page_config(page_title="Time-Delay Estimator", page_icon="⏱️", layout="wide")
st.title("Time-Delay Estimator")
st.caption("Compare statistical and model-based methods for estimating process time delays.")

def load(name):
    p = SNAP / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

with st.sidebar:
    page = st.radio("Navigation", ["Overview", "Stage 1 · Controlled benchmark", "Stage 2 · Synthetic benchmark",
                                   "Stage 3 · Tennessee Eastman", "Stage 4 · Gas furnace", "Estimate from your data"])
    st.divider()
    st.caption("Lag L aligns x[k−L] with y[k]. Positive L means x precedes y.")

if page == "Overview":
    st.subheader("Project overview")
    st.write("A comparative workbench for Pearson, Spearman, mutual information, distance correlation, prewhitened variants, and ARX delay search.")
    a,b,c = st.columns(3)
    a.metric("Estimator families", "7")
    b.metric("Benchmark stages", "4")
    c.metric("Lag convention", "x[k−L] → y[k]")
    st.info("Benchmark pages display saved result snapshots. Raw Tennessee Eastman source data are not included, so Stage 3 cannot be rerun from raw data.")
    pdf = ROOT / "report" / "TDE_report.pdf"
    if pdf.exists():
        st.download_button("Download project report", pdf.read_bytes(), "TDE_report.pdf", "application/pdf")

elif page == "Stage 1 · Controlled benchmark":
    df, within = load("stage1_mae.csv"), load("stage1_within1.csv")
    if df.empty or within.empty:
        st.warning("Stage 1 snapshots are not present in this repository yet.")
    else:
        metric = st.radio("Metric", ["Mean absolute error (samples)", "Within ±1 sample (%)"], horizontal=True)
        view = df if metric.startswith("Mean") else within
        st.dataframe(view.set_index("scenario"), use_container_width=True)
        st.bar_chart(view.set_index("scenario"))

elif page == "Stage 2 · Synthetic benchmark":
    df = load("stage2_all.csv")
    if df.empty:
        st.warning("Stage 2 snapshot is not present in this repository yet.")
    else:
        a,b,c = st.columns(3)
        ns = a.multiselect("Sample size", sorted(df.n.dropna().unique()), default=sorted(df.n.dropna().unique()))
        ms = b.multiselect("Methods", sorted(df.method.dropna().unique()), default=sorted(df.method.dropna().unique()))
        cs = c.multiselect("Relationship", sorted(df.cplx.dropna().unique()), default=sorted(df.cplx.dropna().unique()))
        v = df[df.n.isin(ns) & df.method.isin(ms) & df.cplx.isin(cs)]
        if not v.empty:
            summary = v.groupby("method").agg(runs=("exact","size"), exact_accuracy=("exact","mean"), mae=("err","mean"), median_runtime_s=("t","median")).reset_index()
            summary["exact_accuracy"] *= 100
            st.dataframe(summary, hide_index=True, use_container_width=True)
            st.bar_chart(v.groupby("method").exact.mean().mul(100))
            st.bar_chart(v.groupby("method").err.mean())
            st.download_button("Download filtered results", v.to_csv(index=False), "stage2_filtered.csv")

elif page == "Stage 3 · Tennessee Eastman":
    df = load("stage3_results.csv")
    if df.empty:
        st.warning("Stage 3 snapshot is not present in this repository yet.")
    else:
        ds = st.selectbox("Dataset", sorted(df.ds.unique()))
        v = df[df.ds == ds]
        st.caption("Lag estimates are in samples; one sample corresponds to 3 minutes.")
        st.dataframe(v.pivot(index="pair", columns="method", values="est"), use_container_width=True)
        st.download_button("Download results", v.to_csv(index=False), "stage3_results.csv")

elif page == "Stage 4 · Gas furnace":
    df = load("stage4_gas_furnace.csv")
    if df.empty:
        st.warning("Stage 4 snapshot is not present in this repository yet.")
    else:
        df = df.rename(columns={"Unnamed: 0":"method"})
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.bar_chart(df.set_index("method")["full"])

else:
    st.write("Upload a regularly sampled CSV. Each row is assumed to be one equally spaced sample.")
    f = st.file_uploader("CSV file", type=["csv"])
    if f:
        data = pd.read_csv(f)
        st.dataframe(data.head(10), use_container_width=True)
        cols = data.select_dtypes(include=np.number).columns.tolist()
        if len(cols) < 2:
            st.error("At least two numeric columns are required.")
        else:
            xcol,ycol = st.columns(2)
            xname = xcol.selectbox("Input signal (x)", cols, index=0)
            yname = ycol.selectbox("Output signal (y)", cols, index=1)
            maxlag = st.number_input("Maximum lag (samples)", 1, 200, 30)
            methods = st.multiselect("Estimators", ["Pearson","Spearman","MI","dCorr","Pearson-PW","dCorr-PW","ARX"],
                                     default=["Pearson","Spearman","Pearson-PW","ARX"])
            if st.button("Estimate delay", type="primary"):
                if xname == yname or not methods:
                    st.error("Choose different signals and at least one estimator.")
                else:
                    pair = data[[xname,yname]].replace([np.inf,-np.inf],np.nan).dropna()
                    x,y = pair[xname].to_numpy(float),pair[yname].to_numpy(float)
                    n = len(pair)
                    if n < max(80, int(maxlag)+30):
                        st.error("Not enough valid observations for this lag range.")
                    else:
                        lags = np.arange(int(maxlag)+1); k0 = int(maxlag)+10; k1=n
                        rows, profiles = [], {}
                        bar = st.progress(0)
                        for i,m in enumerate(methods):
                            try:
                                lag,scores = estimate(m,x,y,lags,k0,k1,np.random.default_rng(0))
                                rows.append({"Method":m,"Estimated lag (samples)":lag})
                                profiles[m] = scores
                            except Exception as e:
                                rows.append({"Method":m,"Error":str(e)})
                            bar.progress((i+1)/len(methods))
                        result = pd.DataFrame(rows)
                        st.dataframe(result, hide_index=True)
                        if profiles:
                            st.line_chart(pd.DataFrame(profiles,index=lags))
                        st.download_button("Download estimates", result.to_csv(index=False), "delay_estimates.csv")
