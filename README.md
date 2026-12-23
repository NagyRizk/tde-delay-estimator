# Time-Delay Estimator

A Streamlit dashboard for comparing statistical and model-based process time-delay estimators.

## Features
- Stage 1: controlled first-order-plus-dead-time benchmark results.
- Stage 4: Box–Jenkins gas-furnace benchmark results.
- Upload a regularly sampled CSV, choose input/output signals, and estimate delay with Pearson, Spearman, mutual information, distance correlation, prewhitened variants, and ARX.
- Stage 2 and Stage 3 views are included in the interface but their result snapshot files are not yet in this repository.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Lag convention
A lag L aligns x[k-L] with y[k]. A positive lag means the input precedes the output.

## Data limitations
The Tennessee Eastman raw files are not included. Stage 3 requires its saved result snapshot; the app does not rerun the benchmark from raw data. The Stage 2 full result table and PDF report have not yet been uploaded to this repository.

## Project structure
- `app.py`: Streamlit interface.
- `tde_lib.py`: shared estimator implementations.
- `results_snapshot/`: currently includes Stage 1 summary metrics and Stage 4 gas-furnace estimates.
