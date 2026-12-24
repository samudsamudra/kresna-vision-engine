# ARETA ablation study

Compare all variants with the same synthetic sequence, labels, decision thresholds and event matching. This is a component sensitivity study, not proof of causal effectiveness in field deployment.

| Variant | Added component |
| --- | --- |
| A0 | Static weighted fusion |
| A1 | Adaptive reliability |
| A2 | Time-aware temporal accumulation |
| A3 | Source-validated strong-evidence fast track |
| A4 | Persistence, hysteresis and decision state machine |
| A5 | Hierarchical V/T and A/K aggregation |
| A6 | Context and spatial association |

Cumulative ablations change the availability of a component, not its interpretation. Shared basic numeric/freshness validation is a correctness requirement in every variant. Context association as an experimental toggle must never be mistaken for a safe production setting when disabled. Variant comparisons should expose false positives from deliberately unrelated sources.

Hypotheses to inspect: reliability can suppress a noisy source but can also over-trust an isolated source after renormalization; smoothing can reduce transient crossings but delay sustained alerts and recovery; override can recover TTFA but increase validated-spike false alarms; hysteresis can reduce flicker but prolong review; grouping can limit double influence but attenuate true corroborating indications; association can exclude unrelated evidence but miss real events when location metadata are wrong.

Read the actual ablation JSON/CSV alongside [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md). Do not infer that the longest variant is the best. If A5 and direct fusion match, check for the nested-average identity described in the mathematical formulation. Real labeled ablation evaluation remains pending.
