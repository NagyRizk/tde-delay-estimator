# Delay Time Finder: variable time delay

Run the app: `pip install -r requirements.txt` then `streamlit run app.py`

| File | What it does |
|---|---|
| dtf.py, core.py | Estimator and evidence checks |
| app.py | Streamlit app (CSV upload or demo data) |
| tank.py, benchmark.py | Main heated-tank benchmark (results/heated_tank.csv) |
| woodberry.py | Wood-Berry column check |
| bjorklund.py | Bjorklund benchmark (results/bjorklund.csv) |
| pronto.py | PRONTO processed copy; needs pr/data/processed_data.csv from fetch_data.sh |
| daisy.py | DaISy 97-002 heat exchanger, De Moor (ed.), KU Leuven (run fetch_data.sh first) |
| refinery.py, tep.py | Public data checks (run fetch_data.sh first) |
| phase2.py, v6.py, phase3.py, nonlin.py, cattaldo.py | Earlier experiments |

tep.py takes data file names, e.g. `python tep.py d00.dat d00_te.dat d10_te.dat`.
The heated tank is a simplified linear balance with invented parameters. results/ holds the outputs behind the report.

## Framework upgrade
dtf.py now runs a lag-augmented ARX scan (ARX, not ARX-OE), pre-whitened CCF and distance correlation,
each gated by IAAFT surrogates (99, 99, 19), with a block-bootstrap interval for ARX and
Consistent / Review / Unclear consensus. Closed loop with a setpoint uses CCF only and is always Review.
pronto_raw.py runs the raw 1 Hz PRONTO exports in 30-minute blocks (results/pronto_raw.csv); slow, so
pass day names to batch it, e.g. `python pronto_raw.py <folder> 0912 0626` writes its own file.
PRONTO has no true delays, so these results are not an accuracy measurement.
Not done: SOPDT+Z, Laguerre-DAP, PCMCI+, LSTE, group LASSO, PLS-CON-LOAD.

## Flow-segmented PRONTO run
pronto_flow.py cuts the 0912 day at the operation-log flow changes (results/pronto_segments.csv) and
compares the whole run with and without warping by mixture flow. All four pairs are pressure responses
or flow-to-pressure, so none directly measures fluid transport delay.

## 5 kHz pressure (pronto_hf.py)
Run on 0911 Test5 (air leak, V10 at 0, 5, 10, 15 deg). Adjacent sensors move almost together in 1-20 Hz;
slow-band lags between distant sensors are not stable across 20 s thirds. No transport delay identified.
Mean pressures do not fall monotonically along the line, so check calibration offsets before using them.

## Real single-phase check (ulg.py)
ULg 39 m insulated steel pipe, data_ulg/ copied from github.com/ibpsa/modelica-ibpsa (see that repository's license).
Half-rise delay on six step tests is within about 10% of volume/flow times the pipe-wall factor (1.289).
160104_2 does not fit the single-step method and is unexamined. analyze() itself returns Unclear or fails on these.

Final reports: reports/Delay_Time_Finder_summary.docx and Delay_Time_Finder_journey.docx

Assignment: start with reports/Delay_Time_Finder_assignment_report.docx and DEMO_GUIDE.md. app.py is the assignment app; app_advanced.py has the setpoint, step-test and physics checks. data_synth/ holds the labelled cases.

## Plant cases (test_cases.py, synthetic data)
- Delay at or below 1 sample: Unclear, "too short to resolve" (also in closed loop).
- Bypass, recycle: Review when a clear earlier or later response is found. Skipped in closed loop.
- Laminar spread: tested on one distribution; no dedicated detector.
- Thermal lag: constant wall factor in the physics check only; heat loss is not modelled.
- Fouling: fouling.py warns on a sustained fall of more than 10% in delay x flow (app_advanced.py). Needs measured flow; not a diagnosis.

Thresholds were set on these synthetic cases, so validate them on independent data.
The benchmark and montecarlo.py were rerun with these checks.
On the 120 benchmark runs, 9 operating-change verdicts moved from Consistent to Review; no others changed.

Final report: reports/Delay_Time_Finder_final_report.pdf (and .docx)
