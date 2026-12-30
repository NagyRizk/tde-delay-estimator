# Demo guide

Run:
```bash
pip install -r requirements.txt
streamlit run app.py
```

Suggested demonstration order:
1. Linear: inspect the estimated delay and align the output.
2. Short delay and large delay: compare the range of delays.
3. Changing flow: observe flow-adjusted delay.
4. Operating change: compare individual methods with the combined assessment.
5. Nonlinear: compare nonlinear and linear estimators.
6. Weak excitation: confirm the app refuses to report an unsupported number.
7. Single step: inspect the single-step timing method.
8. Review and export: save an engineer decision and download the review log.
