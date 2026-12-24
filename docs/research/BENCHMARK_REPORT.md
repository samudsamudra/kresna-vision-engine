# Fusion benchmark report

Research classification: synthetic proof-of-concept validation only. Real emergency recognition effectiveness and hardware fusion integration are unverified.

Executed S01-S25 with seed 2026, default configuration, Python 3.14.6 on Windows 11. There are 16 labeled positive events and 10 negative incident recordings; the parallel independent incident contributes its own exposure. Total exposure is 312 incident-recording seconds. This is a very short constructed workload; extrapolated hourly rates have substantial sampling limitations. All algorithms saw the same observations and interval labels.

Artifacts: [comparison JSON](../../artifacts/fusion/final-comparison/results.json), [comparison CSV](../../artifacts/fusion/final-comparison/summary.csv), [ablation JSON](../../artifacts/fusion/final-ablation/results.json). Paths are relative to this document's directory; from the repository root use `artifacts/fusion/final-comparison` and `artifacts/fusion/final-ablation`.

| Algorithm | TP / FN | False alarms | Precision | Recall | F1 | Median / P95 TTFA (s) | Mean / P95 update (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 11 / 5 | 5 | .688 | .688 | .688 | 0 / 1.00 | .286 / .416 |
| M1 | 10 / 6 | 0 | 1.000 | .625 | .769 | 0 / 1.10 | .245 / .311 |
| M2 | 8 / 8 | 0 | 1.000 | .500 | .667 | 0 / 1.30 | .263 / .329 |
| M3 | 16 / 0 | 6 | .727 | 1.000 | .842 | 0 / .50 | .265 / .352 |
| M4 | 16 / 0 | 6 | .727 | 1.000 | .842 | 0 / .50 | .296 / .528 |
| M5 | 11 / 5 | 1 | .917 | .688 | .786 | 0 / 1.00 | .281 / .384 |
| M7 | 12 / 4 | 1 | .923 | .750 | .828 | 1.25 / 1.95 | .312 / .395 |

**ARETA does not dominate.** Maximum and noisy-OR achieve higher synthetic F1 and recall while making more false alarms. M1/M2 produce zero false alarms on this suite but miss more events. M7 detects one additional event versus M5 at the same false-alarm count and adds latency. These data do not identify a deployable winner.

M7's false-alarm rate is 11.54/hour from one unmatched alert over 312 seconds, and its negative-recording FPR is .10. Its missed scenarios are S06 sustained visual distress, S08 blind-spot keyword, S10 correlated visual/temporal and S11 correlated acoustic/keyword. Accepted low-scoring channels can dilute a strong single group; keyword-only support can remain below the decision threshold. The one false alarm is S22 unrelated observations: association rejects unrelated evidence, but the remaining visual indications can still trigger review. This shows association does not guarantee a correct decision.

M7 emits nine additional matched alerts out of 22 notifications (40.9%) under the default cooldown/escalation policy. All nine are matched escalation notifications; matched reminder notifications are zero. The evaluator's broad duplicate metric counts every notification in an already matched truth interval, including legitimate REVIEW_REQUIRED-to-URGENT_REVIEW escalations. These are not additional TP and must not be described as nine repeated false alerts. Instantaneous baselines can start directly in the urgent band and therefore have fewer escalation opportunities. Median recovery is 1.50 s versus .25 s for instantaneous baselines; state transitions are 18.65/minute versus 65/minute for noisy-OR. These trade-offs deserve review rather than concealment.

Tracemalloc was enabled around evaluation, so update timings include allocation tracing overhead. M7 peak traced Python allocations were 1,922,527 bytes; this is not process RSS. Process CPU time / wall time was 97.40% of one core for the M7 run, not a whole-system CPU sample. Values near or slightly above 100% in short runs reflect timer granularity and measurement scope, not a CPU capacity guarantee. This single run has no timing confidence interval and excludes all camera/model/operator work.

The [comparison manifest](../../artifacts/fusion/final-comparison/manifest.json) records source revision `f8f0a29` and scenario data SHA-256 `f1a8cce96e1e04875c467bd9fb4d6df8bbdc8ea354a1d71f61b6463f50fc4229`. Plot generation completed: precision/recall, false alarms/recall, TTFA/false alarms, score-threshold PR, temporal stability and sensor degradation PNG figures are in `artifacts/fusion/final-comparison/plots`. A six-configuration tau-by-coverage sensitivity sweep is in `artifacts/fusion/final-sweep`; no winner was selected from it.

M6 field performance is pending: no labeled independent training/validation/test recordings were provided. No coefficients are invented. The optional module provides recording-disjoint training and held-out calibration reporting.

Reproduce using new output directories (existing files are preserved):

```powershell
.\.venv-ai\Scripts\python.exe -m kresna fusion compare --seed 2026 --output artifacts/fusion/reproduce-comparison --plots
.\.venv-ai\Scripts\python.exe -m kresna fusion ablation --seed 2026 --output artifacts/fusion/reproduce-ablation --plots
```

Interpret recognition and TTFA together. A short TTFA among a few matched events can hide many misses. A high noisy-OR recall can coexist with costly false alarms. Low-coverage high normalized scores, source-validated single-channel spikes, wrong incident association and recovery delay warrant explicit review. Timings measure mathematical fusion only and exclude decoding, YOLO, audio inference and human verification.
