# Time-Delay Estimator

A Streamlit dashboard for comparing statistical and model-based process time-delay estimators.

## Features
- Stage 1: controlled first-order-plus-dead-time benchmark results.
- Stage 2: synthetic multivariable benchmark results (when the Stage 2 snapshot is included).
- Stage 3: saved Tennessee Eastman benchmark estimates.
- Stage 4: Box–Jenkins gas-furnace benchmark.
- Upload a regularly sampled CSV, choose input/output signals, and estimate delay with Pearson, Spearman, mutual information, distance correlation, prewhitened variants, and ARX.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Lag convention
A lag L aligns x[k-L] with y[k]. A positive lag means the input precedes the output.

## Data limitations
The raw Tennessee Eastman files are not included. Stage 3 uses the saved results snapshot. The dashboard does not rerun the Tennessee Eastman benchmark from raw data.

## Project structure
- `app.py`: Streamlit interface.
- `tde_lib.py`: shared estimator implementations.
- `results_snapshot/`: benchmark result files.
- `gas_furnace.csv`: Box–Jenkins gas-furnace data.
