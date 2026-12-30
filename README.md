# Delay Time Finder

Streamlit app for estimating variable process time delays using synthetic benchmark cases or uploaded process data.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Main application files
- `app.py`: Streamlit user interface, signal display, method comparison and review export.
- `dtf.py`: flow warping, delay tracking and evidence/consensus checks.
- `core.py`: prewhitening, correlation, distance-correlation and tracking primitives.
- `assignment_benchmark.py` and `shootout.py`: individual estimator implementations.
- `cases.py`: reproducible synthetic cases with known delays.
- `steptest.py`: single-step timing and optional physics-range check.
- `tank.py`: heated-tank simulation used by the research tests.

## Synthetic cases
The app includes linear, short-delay, large-delay, nonlinear, step-transient, high-noise, single-step, missing-data, multiple-input, changing-flow, weak-excitation and operating-change cases.

## Interpretation
A delay estimate is not automatically proof of a physical transport delay. Check excitation, operating conditions, flow, data quality and consistency across methods before operational use. Results marked Review or Unclear require engineering judgement.
