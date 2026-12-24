# Merge readiness

Status: experimental maintainer review only; **not ready for operational deployment**. No automatic main-branch merge is authorized. Changes belong on `experiment/areta`.

The evaluation is a synthetic proof of concept. Maintainers should inspect comparative and ablation artifacts, actual automated test output and errors rather than presume ARETA is preferable. Recommendation at this stage is to retain the independent opt-in laboratory and gather consented, recording-disjoint labels before selecting any production algorithm or threshold.

| Review requirement | Evidence / remaining limit |
| --- | --- |
| Comparative methods | M0-M5 and M7 mathematical implementations; M6 training infrastructure pending real labels |
| Ablation | A0-A6 cumulative component comparison; synthetic only |
| False alarms | Per-scenario/error artifacts; validate normal activities on recordings later |
| Missed events | Report FN alongside matched TTFA, including missing sensors |
| TTFA | Sample-clock simulation, not camera-to-operator time |
| Compute | Fusion update measurements only; exclude model/video costs |
| Regression | Baseline 74 passing; final result recorded in TEST_REPORT |
| Risks | Uncalibrated quality, correlation, association, thresholds and domain shift |
| Evidence for/against effectiveness | Synthetic changes describe behavior; no field effectiveness claim is supported |
| Recommendation | Preserve laboratory isolation; no deployment algorithm chosen from synthetic accuracy alone |

Maintainer gates before integration: review formulas and failure cases, define a source-specific behavior/reliability adapter, validate synchronized clocks and association, obtain independent recordings/annotations, calibrate thresholds on validation only, freeze and test on held-out sessions, evaluate human workload and privacy retention, then approve a separate integration change. Keep raw/detect/track/pose/behavior/sight modes functional when fusion is disabled. Never map YOLO confidence directly to emergency evidence.
