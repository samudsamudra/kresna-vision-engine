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

Executed seed-2026 fixed-threshold results from `artifacts/fusion/final-ablation`:

| Variant | Precision | Recall | F1 | False alarms/hour | Median TTFA (s) |
| --- | --- | --- | --- | --- | --- |
| A0 | .889 | .500 | .640 | 11.54 | 0 |
| A1 | .917 | .688 | .786 | 11.54 | 0 |
| A2 | .846 | .688 | .759 | 23.08 | .75 |
| A3 | .857 | .750 | .800 | 23.08 | .75 |
| A4 | .857 | .750 | .800 | 23.08 | 1.25 |
| A5 | .857 | .750 | .800 | 23.08 | 1.25 |
| A6 | .923 | .750 | .828 | 11.54 | 1.25 |

On these constructed cases, temporal accumulation A2 worsens precision and latency versus A1, without recall gain; delayed review can outlive a true interval or sustain a false indication. Override A3 recovers one event. State persistence A4 adds .5 s median TTFA without recognition gain. Hierarchy A5 adds no measured recognition benefit over A4 on this suite, so its complexity is not justified by these results alone. Association A6 removes one unmatched false alarm, but one remains. A0 differs from M2 because association is disabled in A0; ablations are cumulative component experiments, not exact aliases of every baseline. No thresholds were selected from these results.

The executed six-configuration sensitivity sweep crosses tau=.3/1/2 seconds with minimum coverage=.15/.25. Median TTFA increases from 1.00 to 1.25 to 2.25 seconds as tau increases. Recognition counts are unchanged across these six configurations, and this coverage change has no observed effect on the constructed suite. This narrow result does not establish threshold insensitivity under other inputs. Results and plots are in `artifacts/fusion/final-sweep`.
