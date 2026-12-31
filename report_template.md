---
title: "Delay Time Finder: final report"
---

# Summary
A tool that estimates process delay and says how far to trust it, tested on twelve synthetic cases from the brief, plant situations beyond them, and real data. It works well on excited, single-path data with a measured flow; it declines on weak evidence; it is a prototype, not a plant system.

# 1. Objective and definitions
Estimate the delay between a manipulated or disturbance variable (MV/DV) and a process variable (PV) from time-series data, and say when the estimate should not be trusted. **Delay** is the wait before the PV starts to respond. **Response time** is how quickly it settles. **Residence time** is how long material stays in equipment. They can differ widely, especially in mixed tanks.

# 2. Literature review
## 2.1 Simple timing and correlation
Onset or half-rise timing reads the delay from one clear step. It is transparent and needs no model, but noise, drift or a second move spoil it, and half-rise time differs from dead time unless input and output are treated alike. Cross-correlation picks the lag of strongest linear association. It is very fast, but autocorrelated signals broaden the peak and feedback biases it. Pre-whitening or phase weighting (GCC-PHAT, Knapp and Carter 1976) sharpens it.

## 2.2 Dynamic model identification
ARX or output-error models are fitted at each candidate delay and the best fit is chosen (Björklund 2003). They separate delay from dynamics, but depend on model structure and excitation. A second-order model with a zero (SOPDT+Z) can represent inverse response. Skogestad (2003) relates neglected lags to effective dead time. Sparse regression (Tibshirani 1996) selects active lags without fixing a structure. Under feedback, two-stage or projection methods use the setpoint to remove controller-induced bias (Forssell and Ljung 1999).

## 2.3 Nonlinear and information measures
Distance correlation (Székely et al. 2007) and mutual information (Kraskov et al. 2004) detect nonlinear dependence. Transfer entropy (Schreiber 2000) also conditions on the output's past, giving direction. All need more data and computing. PCMCI+ (Runge 2020) removes indirect links in multivariable networks.

## 2.4 Time-varying delays
For plug flow, resampling on cumulative volume turns a flow-dependent delay into a constant one. Sliding windows with Viterbi smoothing (Viterbi 1967), Bayesian Markov models or neural trackers follow other changes. Dynamic time warping (Sakoe and Chiba 1978) aligns shapes but does not by itself identify causal delay.

## 2.5 Comparison
| Method | Assumes | Advantages | Disadvantages | Suited to | Tested |
|------|-----|------|-------|------|----|
| Step timing | One clean step | Simple, explainable | One event, noise sensitive | Planned step tests | Yes |
| CCF | Linear, fixed delay | Fast | Autocorrelation, feedback | First screening | Yes |
| GCC-PHAT | Linear, fixed delay | Sharp peak, fast | Amplifies weak bands | Broadband signals | Yes |
| ARX scan | Linear model | Handles dynamics | Model mismatch | Excited linear loops | Yes |
| SOPDT+Z | Low-order linear | Inverse response | Poor if nonlinear | Control tuning | Yes |
| Lasso FIR | Linear, few lags | Selects lags | Spreads correlated lags | Many candidate lags | Yes |
| Distance correlation | Fixed delay | Nonlinear | No direction, costlier | Nonlinear pairs | Yes |
| Mutual information | Stationary | Nonlinear | Noisy estimates | Screening | Yes |
| Transfer entropy | Stationary | Nonlinear, directed | Data hungry, slow | Causal tracing | Yes |
| PCMCI+ | No hidden drivers | Removes indirect links | Costly, assumptions | Plant networks | Pilot only |
| Flow warping | Plug flow, measured flow | Removes flow variation | Not for mixing or pressure | Pipes | Yes |
| Viterbi tracking | Smooth changes | Follows drift | Tuning | Changing delay | Inside tool |
| DTW | Similar shapes | Elastic alignment | Spurious warping | Batches | No |
| Laguerre-DAP | Linear | Sub-sample delay | Basis tuning | Closed-loop events | No |
| PLS selection | Many sensors | Uses collinearity | Needs many tags | Soft sensors | No |
| Neural tracker | Much data | Flexible | Hard to verify | Data-rich plants | No |

**Selection.** Shortlisted to cover each family at modest cost: step timing, CCF, GCC-PHAT, ARX, SOPDT+Z, Lasso, distance correlation, mutual information, transfer entropy and the combined tool. The tool runs ARX, pre-whitened CCF and distance correlation, tests each against surrogate data (Schreiber and Schmitz 1996), tracks changes with Viterbi and returns Consistent, Review or Unclear.

# 3. Test design
Synthetic data with retained true delay; 1 min sampling; 6000 samples per record, split into two separate 3000-sample windows; five noise seeds; 10 evaluations per method and case. The largest lag is 60 min (200 min for the large-delay case). Cases: linear (19 min), short (2 min), large (150 min), nonlinear (squared input), step transients, single step, high noise, 10% missing samples (interpolated), two inputs (19 and 41 min; the first is scored), changing flow, weak excitation, and operating change (19 to 35 min with a gain change). Every method receives the measured flow in the changing-flow case. The score is the median absolute error in minutes. "n/s" means the method does not support that record. Methods are pairwise: in the two-input case the second input acts as a disturbance.

## 3.1 The search for real data
The brief's cases can be simulated, but a simulation written alongside the tool cannot prove accuracy. Real records need a signal carried by the fluid at two points, measured flow, adequate sampling, repeated excitation and known geometry. No source examined met all of these.

| Source | What it offered | Use made of it |
|---|---|---|
| PRONTO air-water rig | 1 Hz process data, 5 kHz pressure, ultrasonic, operating logs | Two-phase stress test |
| Liège 39 m water pipe | Inlet and outlet temperature, flow, geometry | Physics validation |
| DaISy heat exchanger | Flow to outlet temperature | Tested; Unclear |
| Petrobras 3W oil wells | Labelled hydrate and scaling events | Screened only |
| Aachen borehole exchangers | Long-term flow and temperatures | Screened only |
| Published tracer tests | Concrete printing and stream reaches | Set aside: not process pipework |
| External audit of public datasets | Further candidates | Leads only; two claims spot-checked and found wrong |

## 3.2 What PRONTO taught
| Attempt | Outcome |
|---|---|
| 136 thirty-minute blocks of 1 Hz data | 109 Unclear, 23 Review, 4 Consistent |
| 72 segment tests cut at logged flow changes | 60 Unclear; no dependable trend with flow |
| Nine pressure sensors at 5 kHz | Neighbours moved almost together; longer lags not repeatable |
| Water-step response | Mixing pressure reached half its change 26 s after the water: a response time, not a travel time |

The signals tested were pressures. Pressure disturbances travel as waves rather than with the fluid, so their lags are not transport delays. These runs used the estimator as it stood at the time. The lesson: choose a fluid-carried signal before choosing an algorithm.

# 4. Results
## 4.1 Median absolute error (min)
{T1}

{T2}

The tool's error is scored from its tracked estimate even when it says Unclear.

## 4.2 Robustness and runtime
{T3}

Step timing supports only the single-step case, so its percentage is not comparable with the others. Runtimes are on one sandbox CPU and are for relative comparison.

## 4.3 Confidence reported by the tool
{T4}

## 4.4 Further tests
- **Closed loop and false alarms** (50 seeds, 10 s sampling): with setpoint changes the tool's median RMS error was 30 s against 279 s for plain cross-correlation. A flat setpoint was always Unclear. On unrelated signals it reported a delay in 9 of 50 runs, all as Review.
- **Real water pipe** (Liège, 39 m): half-rise delay matched volume/flow with a wall correction within 10% on six records. The step method was designed after seeing these data.
- **Real two-phase rig** (PRONTO): pressure signals did not identify a transport delay.

## 4.5 Beyond the brief: non-traditional plant cases
Synthetic, five seeds each, lags in samples (`test_cases.py`, output in results/plant_cases.txt).

| Case | What the tool does | Result |
|------|------------|-------|
| Single clean path | Reports the delay | Consistent 5/5 |
| Delay below one sample | Says it is too short to resolve | Unclear 5/5 |
| Bypass (30% at 5, 70% at 30) | Flags the earlier response | Review 5/5 |
| Recycle (70% at 10, 30% at 35) | Flags the later response | Review 5/5 |
| Laminar spread | Existing drift check only | Review 5/5 |
| Deposits (volume 30 to 21) | Volume warning from delay x flow | Warned 5/5 |
| No deposits, varying flow | No volume warning | No warning 5/5 |

The bypass and recycle checks look for a direct input effect before or after the main lag, and are skipped in closed loop. The volume warning needs measured flow and fires on a sustained fall of more than 10%; it is not a diagnosis. Thermal lag is handled only as a constant wall factor in the physics check; heat loss is not modelled. These thresholds were set on these same cases.

The bypass and recycle messages also behaved as expected on five new seeds each, and did not appear on 25 ordinary single-path runs. **The volume warning is weaker than the table suggests.** On new seeds it raised no false warning in 10 clean runs, but caught a 15% volume loss in 1 of 5 and a 20% loss in 3 of 5; the table's case is a 30% loss. For laminar spread the tool reports about 16 samples, near first arrival, while the mean residence time is 30. The app does not yet display the volume warning.

# 5. Recommended methods by condition
| Condition | Use | Avoid |
|---|---|---|
| Linear, well excited | CCF or ARX | Mutual information |
| Nonlinear | Transfer entropy, distance correlation or the tool | SOPDT+Z |
| Single planned step | CCF or Lasso, checked by eye on the trend | Distance correlation, MI, TE |
| Variable flow, plug flow | Flow warping first | A single fixed-time delay |
| Operating changes | The tool's tracking | Any one static estimate |
| Weak excitation | Report Unclear; plan a test | Any point value |
| Closed loop | Setpoint projection, review by engineer | Uncorrected correlation |
| Delay below sampling interval | Sample faster; report no number | Rounding to 0 or 1 sample |
| Bypass or recycle | Review the response shape; tracer test | Reporting one delay |
| Possible fouling | Trend delay x flow against a clean baseline | Diagnosing from the trend alone |
| Multiple inputs | Pairwise screening, then a multivariable method | Treating one pair as causal proof |

# 6. Demonstration and failure cases
The app (see DEMO_GUIDE.md) runs each shortlisted method on any case and leads with the combined tool's delay and verdict, lets the user align input and output by that delay, and compares other methods against the true delay, with CSV export and an engineer review log. Failure cases to show: weak excitation (tool says Unclear); operating change (static methods miss it); nonlinear (SOPDT+Z fails); single step (several nonlinear measures fail). An estimate is rejected when it fails the surrogate test, the data are flat or compressed, the peak is at the search limit, or feedback cannot be separated, or the delay is too short to resolve.

# 7. Limitations
- Results come from simplified simulations written by the same project that built the tool.
- Five seeds per case: small differences between methods are not meaningful.
- Method implementations are compact versions, not reference libraries.
- Only the combined tool tests significance; its false-report rate (18% as Review) is too high.
- The app's bootstrap interval covers only the linear model, and is not shown when flow is used.
- Plant-case thresholds were tuned on the cases that test them; bypass, recycle and fouling are untested on real data.
- Laminar flow and thermal lag have no dedicated treatment.
- No real data with variable flow and an independently measured delay has been tested.

# 8. Next steps for plant data
1. Export raw, uncompressed values with quality flags, flow, setpoint and controller mode.
2. Obtain pipe volumes to check estimates against physics.
3. Run planned steps or a tracer test at three or more flow rates.
4. Require two methods to agree before Review, and test on new seeds.
5. Log engineer decisions and validate offline before changing the estimator.

# 9. Development notes
Problems found and fixed during the work, which shaped the design:

- An early upgrade raised closed-loop error from 3.8 to 13.7 samples; fixed and rechecked on further seeds.
- PRONTO gauge pressures were first read as absolute.
- A benchmark harness filtered the output through the setpoint and ignored variable flow, which made every method look poor.
- The step detector accepted multi-step records, then rejected genuine pulses, before reaching its present rule.
- An operating-change test fell exactly between two windows and so tested nothing.

An earlier prototype (flow warping, tracking, and checks on the Björklund, Wood-Berry, refinery and Tennessee Eastman cases) was the starting point; those older experiments were not rerun with the present estimator.

# 10. Code and reproduction
`cases.py` (data), `assignment_benchmark.py` (benchmark), `app.py` (demo), `montecarlo.py` (closed loop and false alarms), `ulg.py` (real pipe), `test_cases.py` (plant cases), `fouling.py` (volume warning), `make_report.py` (this report). PRONTO scripts (`pronto_*.py`) need the dataset downloaded separately. See DEMO_GUIDE.md.

# References
Björklund, S. (2003). *A survey and comparison of time-delay estimation methods in linear systems*. Linköping University. · Forssell, U. and Ljung, L. (1999). Closed-loop identification revisited. *Automatica* 35. · Knapp, C. and Carter, G. (1976). The generalized correlation method for estimation of time delay. *IEEE TASSP* 24. · Kraskov, A. et al. (2004). Estimating mutual information. *Phys. Rev. E* 69. · Runge, J. (2020). Discovering contemporaneous and lagged causal relations. *UAI*. · Sakoe, H. and Chiba, S. (1978). Dynamic programming algorithm optimization for spoken word recognition. *IEEE TASSP* 26. · Schreiber, T. (2000). Measuring information transfer. *Phys. Rev. Lett.* 85. · Schreiber, T. and Schmitz, A. (1996). Improved surrogate data for nonlinearity tests. *Phys. Rev. Lett.* 77. · Skogestad, S. (2003). Simple analytic rules for model reduction and PID tuning. *J. Process Control* 13. · Székely, G. et al. (2007). Measuring and testing dependence by correlation of distances. *Ann. Statist.* 35. · Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *JRSS B* 58. · Viterbi, A. (1967). Error bounds for convolutional codes. *IEEE Trans. Inf. Theory* 13.
