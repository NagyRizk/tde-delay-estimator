"""Delay Time Finder. streamlit run app.py"""
import altair as alt, numpy as np, pandas as pd, streamlit as st
from assignment_benchmark import estimate
from cases import make, CASES, KMAX
from dtf import analyze

TEAL, ORANGE = "#0F766E", "#E8701A"
NAMES = {"Cross-correlation": "ccf", "Phase-weighted correlation": "gcc_phat", "Linear model (ARX)": "arx",
         "Second-order model": "oe_sopdt_z", "Sparse regression": "sparse_fir", "Distance correlation": "dcor",
         "Mutual information": "mutual_info", "Transfer entropy": "transfer_entropy", "Single-step timing": "step timing"}
ABOUT = {"linear": "A well-behaved process. A good place to start.", "weak excitation": "The input barely moves, so the tool should refuse.",
         "changing flow": "The delay rises and falls with flow.", "operating change": "The delay jumps partway through.",
         "nonlinear": "The output follows the square of the input.", "single step": "One step, as in a planned plant test."}
st.set_page_config("Delay Time Finder", page_icon="⏱️", layout="wide")
st.markdown("""<style>.block-container{padding-top:2.2rem;max-width:1100px}
.answer{border-left:8px solid var(--c);padding:.4rem 0 .4rem 1.1rem;margin:.6rem 0 1.2rem}
.answer b{font-size:2.6rem;line-height:1.15;display:block}.answer span{color:var(--c);font-weight:600}</style>""", unsafe_allow_html=True)

def guess(cols, words, default):
    return next((i for i, c in enumerate(cols) if any(w in c.lower() for w in words)), min(default, len(cols)-1))

def prepare(raw, tc, ic, oc, fc):
    """Numeric input, output and flow with gaps filled; also returns how many cells were filled."""
    num = raw[[ic, oc] + ([] if fc is None else [fc])].apply(pd.to_numeric, errors="coerce")
    gaps = int(num.isna().sum().sum()); num = num.interpolate(limit_direction="both")
    return dict(u=num[ic].values, y=num[oc].values, flow=None if fc is None else num[fc].values,
                time=raw[tc].values, gaps=gaps, names=(ic, oc))

@st.cache_data(show_spinner="Weighing the evidence…")
def headline(u, y, flow, kmax):
    return analyze(u, y, flow, kmax=kmax)

st.title("Delay Time Finder")
st.write("How long after you change an input does the process start to respond?")

with st.sidebar:
    st.header("Your data")
    source = st.radio("Source", ["Try an example", "Upload a CSV"], label_visibility="collapsed")
    truth = None
    if source == "Try an example":
        case = st.selectbox("Example", CASES, format_func=str.capitalize)
        st.caption(ABOUT.get(case, "A test case with a known delay."))
        df = make(case, 0).iloc[:3000].interpolate(limit_direction="both")
        d = prepare(df, "minute", "u", "y", "flow" if "flow" in df else None)
        d["names"] = ("Input", "Output"); truth, dt, kmax, label = df.true_delay.values, 1.0, KMAX[case], case
    else:
        file = st.file_uploader("CSV with a header row", type="csv")
        if file is None:
            st.info("Upload a file with a time column, an input and an output. Flow is optional."); st.stop()
        raw = pd.read_csv(file); cols = list(raw.columns); label = file.name
        if len(cols) < 3: st.error("The file needs at least three columns: time, input and output."); st.stop()
        tc = st.selectbox("Time column", cols, guess(cols, ["time", "date", "minute"], 0))
        ic = st.selectbox("Input (what you change)", cols, guess(cols, ["mv", "dv", "valve", "input", ".op"], 1))
        oc = st.selectbox("Output (what responds)", cols, guess(cols, ["pv", "output", "temp"], 2))
        fc = st.selectbox("Flow (optional)", ["None"] + cols)
        dt = st.number_input("Minutes between samples", 0.001, 1440.0, 1.0, format="%.3f")
        kmax = int(st.number_input("Longest delay to search (min)", dt, 100000.0, 60*dt)/dt)
        d = prepare(raw, tc, ic, oc, None if fc == "None" else fc)

u, y, flow = d["u"], d["y"], d["flow"]
try:
    res = headline(u, y, flow, kmax)
except ValueError as e:
    st.error("This record can't be analysed: %s. Try a longer record or a shorter search range." % e); st.stop()
verdict = res["verdict"]
delay = None if verdict == "Unclear" else float(np.median(res["tracked"]))*dt
colour = {"Consistent": TEAL, "Review": "#B45309", "Unclear": "#B91C1C"}[verdict]
meaning = {"Consistent": "The methods agree. Check it against your process knowledge.",
           "Review": "There is evidence, but something needs an engineer's eye.",
           "Unclear": "The data can't support a number. Don't retune anything from this."}[verdict]
st.markdown('<div class="answer" style="--c:%s"><b>%s</b><span>%s.</span> %s</div>' % (
    colour, "No delay reported" if delay is None else "%.1f minutes" % delay, verdict, meaning), unsafe_allow_html=True)
if delay is not None and flow is None:
    st.write("95%% bootstrap interval from the linear model: %.1f to %.1f minutes." % tuple(c*dt for c in res["ci"]))
for r in res["reasons"]: st.write("• " + r.capitalize())
if truth is not None: st.caption("Example data, so the true delay is known: %.1f minutes (median)." % np.median(truth))
if d["gaps"]: st.caption("%d missing values were filled by interpolation." % d["gaps"])

see, compare, review = st.tabs(["See the delay", "Compare methods", "Review and export"])
with see:
    n = len(u); width = min(n, max(300, 6*int((delay or 0)/dt)))
    start = st.slider("Scroll through the record (sample number)", 0, max(1, n-width), 0)
    shift = delay is not None and st.toggle("Slide the output back by the delay. If the estimate is right, the shapes line up.")
    k = int(round(delay/dt)) if shift else 0
    i = np.arange(start, min(start+width, n-k))
    z = lambda v: (v-np.mean(v))/(np.std(v)+1e-12)
    long = pd.concat([pd.DataFrame({"sample": i, "value": z(u)[i], "signal": d["names"][0]}),
                      pd.DataFrame({"sample": i, "value": z(y)[i+k], "signal": d["names"][1]})])
    st.altair_chart(alt.Chart(long).mark_line().encode(x=alt.X("sample:Q", title="Sample"), y=alt.Y("value:Q", title="Scaled value"),
        color=alt.Color("signal:N", title=None, scale=alt.Scale(domain=list(d["names"]), range=[TEAL, ORANGE]),
                        legend=alt.Legend(orient="top"))).properties(height=340), width="stretch")

with compare:
    st.write("Run other methods on the same data to see whether they agree.")
    picked = st.multiselect("Methods", list(NAMES), ["Cross-correlation", "Linear model (ARX)", "Sparse regression"])
    key = (label, kmax, dt, tuple(picked))
    if st.button("Compare", type="primary"):
        rows = []
        for name in picked:
            row = {"Method": name}
            try: out = estimate(NAMES[name], u, y, flow, kmax)
            except ValueError: out = None
            if out is None: row["Note"] = "Doesn't apply to this record"
            else:
                row["Delay (min)"] = round(float(np.median(out[0]))*dt, 1)
                if truth is not None: row["Error (min)"] = round(float(np.median(np.abs(out[0]-truth))), 1)
            rows.append(row)
        st.session_state["cmp"] = (key, pd.DataFrame(rows))
    if st.session_state.get("cmp", (None,))[0] == key:
        table = st.session_state["cmp"][1]
        if "Delay (min)" in table:
            ch = alt.Chart(table.dropna(subset=["Delay (min)"])).mark_circle(size=180, color=TEAL).encode(x="Delay (min):Q", y=alt.Y("Method:N", title=None))
            if truth is not None:
                ch += alt.Chart(pd.DataFrame({"x": [np.median(truth)]})).mark_rule(color=ORANGE, strokeWidth=2).encode(x="x:Q")
                st.caption("The orange line marks the true delay.")
            st.altair_chart(ch, width="stretch")
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("These single methods don't test whether their answer could be chance. Only the headline result does.")
        st.download_button("Download comparison", table.to_csv(index=False), "delay_comparison.csv")

with review:
    with st.form("review"):
        who = st.text_input("Your name")
        action = st.radio("Decision", ["Accept", "Edit", "Mark unclear"], horizontal=True)
        edited = st.number_input("Corrected delay in minutes (used only with Edit)", 0.0)
        why = st.text_input("Reason")
        if st.form_submit_button("Save review"):
            st.session_state.setdefault("log", []).append(dict(saved=pd.Timestamp.now().round("s"), reviewer=who, data=label,
                input=d["names"][0], output=d["names"][1], window="%s to %s" % (d["time"][0], d["time"][-1]),
                method="combined tool", verdict=verdict, estimate_min=delay, decision=action,
                edited_min=edited if action == "Edit" else None, reason=why))
            st.success("Review saved.")
    if "log" in st.session_state:
        log = pd.DataFrame(st.session_state["log"]); st.dataframe(log, hide_index=True)
        st.download_button("Download review log", log.to_csv(index=False), "review_log.csv")
