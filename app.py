"""Delay Time Finder — Streamlit entry point."""
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from assignment_benchmark import estimate
from cases import make, CASES, KMAX
from dtf import analyze

st.set_page_config(page_title="Delay Time Finder", page_icon="⏱️", layout="wide")
st.title("Delay Time Finder")
st.write("Estimate how long after an input change a process output begins to respond.")

with st.sidebar:
    st.header("Your data")
    source = st.radio("Source", ["Try an example", "Upload a CSV"])
    if source == "Try an example":
        case = st.selectbox("Synthetic case", CASES, format_func=str.capitalize)
        df = make(case, 0).iloc[:3000].interpolate(limit_direction="both")
        u, y = df.u.to_numpy(), df.y.to_numpy()
        flow = df.flow.to_numpy() if "flow" in df else None
        truth = df.true_delay.to_numpy()
        label, dt, kmax = case, 1.0, KMAX[case]
        time_values = df.minute.to_numpy()
        names = ("Input", "Output")
    else:
        uploaded = st.file_uploader("Upload a CSV with a header row", type=["csv"])
        if uploaded is None:
            st.info("Upload a CSV to begin. It should contain a time column, input, and output. Flow is optional.")
            st.stop()
        raw = pd.read_csv(uploaded)
        cols = list(raw.columns)
        if len(cols) < 3:
            st.error("The CSV needs at least three columns: time, input, and output.")
            st.stop()
        tc = st.selectbox("Time column", cols, index=0)
        ic = st.selectbox("Input (what you change)", cols, index=min(1, len(cols)-1))
        oc = st.selectbox("Output (what responds)", cols, index=min(2, len(cols)-1))
        fc = st.selectbox("Flow (optional)", ["None"] + cols)
        dt = st.number_input("Minutes between samples", min_value=0.001, value=1.0)
        kmax = int(st.number_input("Longest delay to search (minutes)", min_value=float(dt), value=float(60*dt))/dt)
        if ic == oc:
            st.error("Input and output must be different columns.")
            st.stop()
        selected = [ic, oc] + ([] if fc == "None" else [fc])
        numeric = raw[selected].apply(pd.to_numeric, errors="coerce")
        gaps = int(numeric.isna().sum().sum())
        numeric = numeric.interpolate(limit_direction="both")
        u, y = numeric[ic].to_numpy(), numeric[oc].to_numpy()
        flow = None if fc == "None" else numeric[fc].to_numpy()
        truth, label, time_values, names = None, uploaded.name, raw[tc].to_numpy(), (ic, oc)

if not np.isfinite(u).all() or not np.isfinite(y).all():
    st.error("Input or output still contains missing or non-numeric values.")
    st.stop()
if flow is not None and not np.isfinite(flow).all():
    st.error("Flow contains missing or non-numeric values.")
    st.stop()

try:
    result = analyze(u, y, flow, kmax=kmax)
except ValueError as exc:
    st.error(f"Unable to analyse this record: {exc}")
    st.stop()

verdict = result["verdict"]
delay = None if verdict == "Unclear" else float(np.median(result["tracked"])) * dt
if verdict == "Consistent":
    st.success(f"Estimated delay: {delay:.1f} minutes")
elif verdict == "Review":
    st.warning(f"Estimated delay: {delay:.1f} minutes — engineer review recommended")
else:
    st.error("No delay reported — the data do not support a reliable estimate.")

for reason in result["reasons"]:
    st.write("• " + reason.capitalize())
if truth is not None:
    st.caption(f"Synthetic example; known median delay: {np.median(truth):.1f} minutes.")
if source == "Upload a CSV" and gaps:
    st.caption(f"{gaps} missing numeric values were filled by interpolation.")

tab_signal, tab_compare, tab_review = st.tabs(["Signals and delay", "Compare methods", "Review and export"])
with tab_signal:
    plot = pd.DataFrame({"Sample": np.arange(len(u)), names[0]: u, names[1]: y})
    st.line_chart(plot.set_index("Sample"), height=340)
    if delay is not None:
        st.metric("Estimated delay", f"{delay:.1f} min")
        st.caption("Toggle the alignment below to compare the input with the output shifted back by the estimated delay.")
        shift = st.toggle("Align output by estimated delay")
        k = max(0, int(round(delay/dt))) if shift else 0
        idx = np.arange(max(0, len(u)-k))
        scaled = pd.DataFrame({
            names[0]: (u[idx]-np.mean(u))/(np.std(u)+1e-12),
            names[1]: (y[idx+k]-np.mean(y))/(np.std(y)+1e-12)
        }, index=idx)
        st.line_chart(scaled, height=300)

with tab_compare:
    st.write("Compare individual methods against the combined evidence assessment.")
    method_names = {
        "Cross-correlation": "ccf", "Phase-weighted correlation": "gcc_phat",
        "Linear model (ARX)": "arx", "Second-order model": "oe_sopdt_z",
        "Sparse regression": "sparse_fir", "Distance correlation": "dcor",
        "Mutual information": "mutual_info", "Transfer entropy": "transfer_entropy",
        "Single-step timing": "step timing"
    }
    chosen = st.multiselect("Methods", list(method_names), default=["Cross-correlation", "Linear model (ARX)", "Sparse regression"])
    if st.button("Compare methods", type="primary"):
        rows = []
        for title in chosen:
            try:
                estimate_result = estimate(method_names[title], u, y, flow, kmax)
                if estimate_result is None:
                    rows.append({"Method": title, "Note": "Not applicable to this record"})
                else:
                    row = {"Method": title, "Delay (min)": round(float(np.median(estimate_result[0]))*dt, 2)}
                    if truth is not None:
                        row["Absolute error (min)"] = round(float(np.median(np.abs(estimate_result[0]-truth))), 2)
                    rows.append(row)
            except (ValueError, np.linalg.LinAlgError) as exc:
                rows.append({"Method": title, "Note": str(exc)})
        st.session_state["comparison"] = pd.DataFrame(rows)
    if "comparison" in st.session_state:
        table = st.session_state["comparison"]
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.download_button("Download comparison CSV", table.to_csv(index=False), "delay_comparison.csv")

with tab_review:
    with st.form("review_form"):
        reviewer = st.text_input("Reviewer")
        decision = st.radio("Decision", ["Accept", "Edit", "Mark unclear"], horizontal=True)
        edited = st.number_input("Corrected delay (minutes)", min_value=0.0)
        reason = st.text_input("Reason / comments")
        save = st.form_submit_button("Save review")
    if save:
        st.session_state.setdefault("reviews", []).append({
            "saved": pd.Timestamp.now().round("s"), "reviewer": reviewer, "data": label,
            "input": names[0], "output": names[1], "verdict": verdict,
            "estimated_delay_min": delay, "decision": decision,
            "edited_delay_min": edited if decision == "Edit" else None, "reason": reason
        })
    if "reviews" in st.session_state:
        reviews = pd.DataFrame(st.session_state["reviews"])
        st.dataframe(reviews, hide_index=True, use_container_width=True)
        st.download_button("Download review log", reviews.to_csv(index=False), "review_log.csv")
