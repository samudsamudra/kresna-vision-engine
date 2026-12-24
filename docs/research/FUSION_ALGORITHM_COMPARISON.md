# Fusion algorithm comparison

All methods share evidence validation, minimum coverage, notification deduplication and result schema. Baselines use instantaneous bands; M7 adds its specified temporal/persistence policy. Thus headline M7-versus-baseline comparisons assess the complete configured decision policy as well as aggregation. Use cumulative ablations to isolate components. Algorithm outputs are indication scores, with no calibrated emergency-probability interpretation.

| ID | Method | Formula / purpose | Principal limitation |
| --- | --- | --- | --- |
| M0 | Visual-only | Weighted V/T among accepted visual evidence | Blind to acoustic-only events |
| M1 | Audio-only | Weighted A/K among accepted audio evidence | Acoustic models/localization unavailable |
| M2 | Weighted linear | sum w_i x_i over accepted observations | Missing channels reduce total support; this is not a negative observation |
| M3 | Maximum | max accepted x_i | Vulnerable to individual spikes |
| M4 | Noisy-OR | 1-product(1-x_i) | Correlation can inflate score; no independence validation |
| M5 | Reliability-weighted | sum w_i q_i x_i / sum w_i q_i | Low coverage can yield high normalized E |
| M6 | Logistic | sigmoid(b+beta dot features) | Requires independent labeled training/validation/test recordings |
| M7 | ARETA | M5 plus time, decisions, optional hierarchy and association | More parameters, latency and unvalidated quality assumptions |

M2 retains its original denominator of one; missing contributions are omitted and explicitly reported. M0/M1 renormalize their modality subset. No accepted evidence produces UNKNOWN rather than a numeric zero. M3/M4 exclude unavailable and expired evidence. Any common minimum-reliability/association rules must be kept identical when comparing methods.

The M6 features concatenate four imputed scores, four explicit missing flags, four reliability values and optionally six pairwise score products. Training uses scikit-learn logistic regression with fixed seed, with model coefficients serialized to JSON. Inference requires no scikit-learn. Three caller-provided partitions must be nonempty and recording IDs disjoint. Training requires both labels; class balance, sample adequacy and unseen domains remain the researcher's responsibility. The module refuses missing training infrastructure rather than supplying fabricated coefficients.

```powershell
.\.venv-ai\Scripts\python.exe -m pip install -r requirements-fusion.txt
.\.venv-ai\Scripts\python.exe -m kresna.fusion.logistic train.json validation.json test.json --model logistic-model.json --report logistic-evaluation.json
```

Each partition is a JSON array of `{ "recording_id": "session-01", "label": 1, "scores": {"V":0.8,"T":null,"A":null,"K":null}, "reliability":{"V":0.9} }`. Use independent sessions; never rename the same recording to bypass separation. The optional model command reports Brier score, equal-width positive-class ECE, reliability bins and fixed-threshold accuracy. It does not fit post-hoc calibration or tune a decision threshold. No real labeled fusion dataset is supplied, so empirical M6 evaluation is pending.

Actual synthetic comparative results belong in [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md), not in method claims. Recommendation must balance misses, false alarms, TTFA, recovery, robustness and cost. Simpler methods may be preferable.
