# Merge readiness

Status: experimental maintainer review only; **not ready for operational deployment**. No automatic main-branch merge is authorized. Changes belong on `experiment/areta`.

The evaluation is a synthetic proof of concept. Maintainers should inspect comparative and ablation artifacts, actual automated test output and errors rather than presume ARETA is preferable. Recommendation at this stage is to retain the independent opt-in laboratory and gather consented, recording-disjoint labels before selecting any production algorithm or threshold.

| Review requirement | Evidence / remaining limit |
| --- | --- |
| Comparative methods | M3/M4 F1 .842 exceed M7 .828, with more false alarms; M6 pending real labels |
| Ablation | A2 worsens precision/latency; A5 hierarchy has no added recognition benefit; A6 reduces false alarms |
| False alarms | M7 one unmatched alarm in S22; 11.54/hour extrapolated from 312 seconds; negative recording FPR .10 |
| Missed events | M7 misses 4/16 events: S06, S08, S10, S11; see BENCHMARK_REPORT |
| TTFA | M7 median 1.25 s/P95 1.95 s among matched events; sample clock only |
| Compute | M7 mean .312 ms/P95 .395 ms under allocation tracing; exclude model/video costs |
| Regression | Baseline 74 passing; final full suite 161 passing in 15.90 s; see TEST_REPORT |
| Risks | Uncalibrated quality, correlation, association, thresholds and domain shift |
| Evidence for/against effectiveness | Synthetic changes describe behavior; no field effectiveness claim is supported |
| Recommendation | Preserve laboratory isolation; no deployment algorithm chosen from synthetic accuracy alone |

Maintainer gates before integration: review formulas and failure cases, define a source-specific behavior/reliability adapter, validate synchronized clocks and association, obtain independent recordings/annotations, calibrate thresholds on validation only, freeze and test on held-out sessions, evaluate human workload and privacy retention, then approve a separate integration change. Keep raw/detect/track/pose/behavior/sight modes functional when fusion is disabled. Never map YOLO confidence directly to emergency evidence.
