# Process Delay Time Finder

A Streamlit application for estimating process time delay from synthetic benchmark cases or uploaded process data.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Application workflow

1. Choose a labelled synthetic case or upload a CSV.
2. Select the input/manipulated variable and output/process variable.
3. Choose the maximum lag and estimation methods.
4. Run the comparison and inspect the estimated delay and evidence labels.
5. Optionally record an engineer review and download the results.

The synthetic cases include linear and nonlinear response, short and long delays, changing flow, operating changes, weak excitation, multiple inputs, noise, and missing samples.

## Main files

- `app.py` — Streamlit interface and review workflow.
- `assignment_benchmark.py` — estimator interface used by the app.
- `cases.py` — reproducible synthetic process data.
- `requirements.txt` — minimal Streamlit runtime dependencies.

The repository also retains the earlier benchmark scripts and reports. Some optional research scripts use additional packages or external datasets and are not required to run the Streamlit app.

## Interpretation

A delay estimate is not automatically proof of a physical transport delay. Check excitation, operating conditions, flow, data quality, and consistency across methods before using an estimate operationally. The app's simplified comparison methods are exploratory; treat results marked Review or Unclear accordingly.
