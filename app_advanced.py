import numpy as np, pandas as pd, streamlit as st
from dtf import analyze
from steptest import step_delay, physics_check
from tank import simulate, TS
from fouling import volume_check

st.title("Delay Time Finder")
demo = st.checkbox("Use demo data (heated tank, flow drops)")
if demo:
    u, y, F, r, D = simulate("flow drop", 0)
    df = pd.DataFrame({"input": u, "output": y, "flow": F}); ts = TS
else:
    f = st.file_uploader("CSV with evenly spaced rows", type="csv")
    if f is None: st.stop()
    df = pd.read_csv(f)
    ts = st.number_input("Sampling interval (minutes)", min_value=0.001, value=1.0, format="%.3f")
cols = list(df.select_dtypes("number").columns)
if len(cols) < 2: st.error("Need at least two numeric columns."); st.stop()
inp = st.selectbox("Input (MV or DV)", cols, index=0)
out = st.selectbox("Output (PV)", cols, index=1)
flow = st.selectbox("Flow along the delayed path (optional)", ["none"]+cols, index=cols.index("flow")+1 if "flow" in cols else 0)
sp = st.selectbox("Setpoint (optional, closed loop)", ["none"]+cols)
kmax = st.number_input("Longest delay to search (samples)", 10, 500, 80)
if inp == out: st.error("Input and output must differ."); st.stop()
used = [c for c in (inp, out, flow, sp) if c != "none"]
if df[used].isna().any().any(): st.error("Selected columns have gaps. Fill or cut them first."); st.stop()
vol = st.sidebar.number_input("Volume along the path (litres, 0 = unknown)", 0.0)
q = st.sidebar.number_input("Mean flow (litres/s)", 0.0, format="%.3f")
wall = st.sidebar.number_input("Thermal wall factor (1 for concentration)", 1.0, 5.0, 1.0,
    help="Temperature signals only. Treated as constant; heat loss is not modelled.")
def show_physics(seconds):
    if vol > 0 and q > 0:
        status, expected = physics_check(seconds, vol, q, wall)
        st.write("Physics check: expected %.0f s, estimate is %s." % (expected, status))
        return status
    st.write("Physics check: can't assess.")
if st.checkbox("This record is a single step test"):
    k = step_delay(df[inp], df[out])
    if k is None: st.error("Unclear: not a single clean step with the input leading.")
    else: st.warning("Review (one step, no significance test): delay %.2f min" % (k*ts)); show_physics(k*ts*60)
    st.stop()
try:
    res = analyze(df[inp], df[out], None if flow=="none" else df[flow], None if sp=="none" else df[sp], kmax=int(kmax))
except ValueError as e:
    st.error(str(e)); st.stop()
{"Consistent": st.success, "Review": st.warning, "Unclear": st.error}[res["verdict"]](res["verdict"])
for reason in res["reasons"]: st.write("- " + reason)
st.table(pd.DataFrame([(n, l, p, p <= 0.05) for n, (l, p) in res["methods"].items()],
                      columns=["method", "lag (samples, flow-adjusted)", "surrogate p", "passes"]))
st.write("ARX 95%% block-bootstrap interval: %.0f to %.0f samples" % res["ci"])
if res["verdict"] == "Unclear":
    st.write("No delay is reported. Get uncompressed data or a planned excitation test."); st.stop()
v = volume_check(res["volume"])
if v is not None:
    msg = "Apparent volume (delay x flow) changed %+.0f%% from the start of the record." % (100*v["change"])
    if v["warn"]: st.warning(msg + " Check for deposits, bypassing, a changed flow path, flowmeter error or a thermal effect.")
    else: st.write(msg)
curve = pd.DataFrame({"delay (min)": res["tracked"]*ts}, index=np.arange(len(df))*ts)
lo, hi = np.percentile(curve, [5, 95])
st.metric("Delay range (min, 5th to 95th percentile)", "%.1f to %.1f" % (lo, hi))
st.line_chart(curve)
st.download_button("Download delay trajectory", curve.to_csv(index_label="time_min"), "delay.csv")
if show_physics(float(np.median(res["static"]))*ts*60) == "outside range":
    st.warning("Outside the physics range: treat this as Review at best.")
