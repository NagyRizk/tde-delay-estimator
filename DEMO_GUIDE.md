# Demo guide
    pip install -r requirements.txt
    streamlit run app.py            # assignment app
    streamlit run app_advanced.py   # setpoint, step-test and physics checks
The headline shows the delay (or "No delay reported") and its verdict. Suggested order, choosing the example on the left:
1. Linear: switch on "Slide the output back by the delay" and watch the shapes line up.
2. Large delay, short delay: the same tool across delay scales.
3. Changing flow: flow is used automatically.
4. Operating change: in Compare methods, single methods miss the change.
5. Nonlinear: compare Transfer entropy with Second-order model (fails).
6. Weak excitation: the tool refuses to give a number (the key failure case).
7. Single step: add Single-step timing.
8. Plant cases: run python test_cases.py; in app_advanced.py tick the demo data to see the delay x flow line.
Finish in Review and export: save a decision and download the log.
Reproduce: python cases.py; python assignment_benchmark.py (resumes from results/assignment.csv; delete it to start again).
