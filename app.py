"""Delay Time Finder (assignment app). streamlit run app.py"""
import numpy as np, pandas as pd, streamlit as st
from assignment_benchmark import estimate, METHODS
from cases import make, CASES, KMAX

st.set_page_config(page_title="Process Delay Time Finder", page_icon="⏱️", layout="wide")
st.title("Process Delay Time Finder")
st.caption("Estimate process delays using synthetic benchmark cases or your own time-series CSV.")

src = st.sidebar.radio("Data", ["Synthetic case", "Upload CSV"])
truth = flow = None
if src == "Synthetic case":
    case = st.sidebar.selectbox("Case", CASES)
    seed = st.sidebar.number_input("Noise seed", 0, 999, 0)
    df = make(case, int(seed)).iloc[:3000].interpolate(limit_direction="both")
    t, u, y, truth, dt, kmax = df.minute, df.u, df.y, df.true_delay.values, 1.0, KMAX[case]
    flow = df.flow.values if "flow" in df else None
    names = ("input", "PV")
else:
    file = st.sidebar.file_uploader("CSV", type="csv")
    if file is None:
        st.info("Upload a CSV with evenly sampled rows to begin.")
        st.stop()
    raw = pd.read_csv(file)
    if raw.shape[1] < 3:
        st.error("CSV needs at least three columns: time, input, and output.")
        st.stop()
    cols = list(raw.columns)
    tc = st.sidebar.selectbox("Time column (display only)", cols)
    ic = st.sidebar.selectbox("MV / DV", cols, 1)
    oc = st.sidebar.selectbox("PV", cols, 2)
    fc = st.sidebar.selectbox("Flow (optional)", ["none"] + cols)
    dt = st.sidebar.number_input("Sampling interval (min)", 0.001, 1440.0, 1.0)
    kmax = max(1, int(st.sidebar.number_input("Largest lag (min)", dt, 100000.0, 30.0*dt) / dt))
    num = raw[[ic, oc] + ([] if fc == "none" else [fc])].apply(pd.to_numeric, errors="coerce")
    st.write("Missing values filled by interpolation: %d" % int(num.isna().sum().sum()))
    num = num.interpolate(limit_direction="both")
    t, u, y, names = raw[tc], num[ic], num[oc], (ic, oc)
    flow = None if fc == "none" else num[fc].values

if u.std() == 0 or y.std() == 0:
    st.error("Input and output signals must both vary.")
    st.stop()
st.subheader("Signals")
st.line_chart(pd.DataFrame({names[0]: ((u-u.mean())/u.std()).values, names[1]: ((y-y.mean())/y.std()).values}))
chosen = st.multiselect("Methods", METHODS, ["tool consensus", "ccf", "arx"])
if st.button("Run comparison", type="primary"):
    if not chosen:
        st.warning("Select at least one method.")
        st.stop()
    rows = []
    for m in chosen:
        try:
            full = estimate(m, u.values, y.values, flow, kmax)
        except ValueError as e:
            rows.append({"method": m, "evidence": "not run: %s" % e})
            continue
        parts = []
        flow_parts = [None, None] if flow is None else np.array_split(flow, 2)
        for a, b, f in zip(np.array_split(u.values, 2), np.array_split(y.values, 2), flow_parts):
            try:
                parts.append(estimate(m, a, b, f, kmax))
            except ValueError:
                parts.append(None)
        if full is None:
            rows.append({"method": m, "evidence": "unsupported for this data"})
            continue
        d = float(np.median(full[0]))*dt
        half = [float(np.median(p[0]))*dt for p in parts if p is not None]
        row = {"method": m, "delay_min": round(d, 2),
               "half_record_range": "%.1f to %.1f" % (min(half), max(half)) if half else "n/a",
               "evidence": full[1] or ("Review" if half and max(half)-min(half) > max(2*dt, .1*d) else "not tested")}
        if truth is not None:
            row["error_min"] = round(float(np.median(np.abs(full[0]-truth))), 2)
        if full[1] == "Unclear":
            row.pop("delay_min", None)
            row.pop("error_min", None)
        rows.append(row)
    st.session_state["res"] = pd.DataFrame(rows)

if "res" in st.session_state:
    if truth is not None:
        st.write("True delay (median): %.1f min" % np.median(truth))
    res = st.session_state["res"]
    st.dataframe(res, use_container_width=True)
    st.caption("Half-record range measures stability; it is not a confidence interval. Only tool consensus tests significance.")
    st.download_button("Download results CSV", res.to_csv(index=False), "delay_results.csv")
    st.subheader("Engineer review")
    who = st.text_input("Reviewer")
    pick = st.selectbox("Method reviewed", res.method)
    action = st.radio("Decision", ["Accept", "Edit", "Mark unclear"], horizontal=True)
    edited = st.number_input("Edited delay (min)", 0.0) if action == "Edit" else None
    why = st.text_input("Reason")
    if st.button("Log review"):
        st.session_state.setdefault("log", []).append(dict(
            time=pd.Timestamp.now(),
            reviewer=who,
            data=case if src == "Synthetic case" else file.name,
            rows="%s to %s" % (t.iloc[0], t.iloc[-1]) if hasattr(t, "iloc") else "",
            tags="%s -> %s" % names,
            method=pick,
            estimate=res.set_index("method").get("delay_min", pd.Series(dtype=float)).get(pick),
            decision=action, edited=edited, reason=why))
    if "log" in st.session_state:
        log = pd.DataFrame(st.session_state["log"])
        st.dataframe(log, use_container_width=True)
        st.download_button("Download review log", log.to_csv(index=False), "review_log.csv")
