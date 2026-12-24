# ARETA specification

Version 0.1.0-experimental. ARETA means Adaptive Reliability and Evidence Temporal Aggregation. It is a candidate combination of established techniques, with no demonstrated novelty or field effectiveness. Scores request human verification; they neither establish criminal conduct nor dispatch services.

The repository already contains capture, YOLO detection, ByteTrack, pose geometry, temporal behavioral heuristics, event cooldown/zones, metadata export and offline behavioral evaluation. This experiment adds an independent CPU fusion laboratory. Existing run modes retain their behavior. No microphone, acoustic distress classifier, speech recognizer or acoustic localization is supplied by this work. YOLO detection confidence is not a behavioral emergency score.

The common interface is `update(EvidenceBundle) -> FusionResult`, plus `reset()`. Evidence distinguishes an observed zero from absent score, unavailable sensor, expired timestamp, rejected association and low quality. Each observation carries modality V/T/A/K, score, quality, availability, timestamp, source identifier, location, optional incident correlation, model version, provenance and a source-validation flag. Use a single seconds clock for a stream; use local monotonic time for live acquisition and processing latency. Wall-clock timestamps require conversion by an upstream adapter.

```mermaid
flowchart LR
    S[Synthetic / CSV / JSON / recorded model metadata] --> B[Evidence bundle]
    F[Future authorized model adapters] --> B
    B --> V[Numeric, timestamp, freshness and association validation]
    V --> Q[Reliability and evidence coverage]
    Q --> M[Interchangeable fusion methods]
    M --> T[Incident temporal state]
    T --> D[Decision and notification state]
    D --> R[Structured explanation for human review]
```

ARETA keeps incident-specific history, validates duplicate and out-of-order observations, exposes coverage, smooths using elapsed time, and supports a validated strong-evidence fast track. Unknown acoustic direction remains uncertain; a sound cannot be attributed to a visible person without an explicit association. Upstream incident identifiers must be anonymous and session scoped. This engine does not infer incident identity from images or sound.

The strong-evidence flag is an adapter assertion, not a second model confidence. Default override validation accepts only explicitly synthetic provenance, a synthetic model version and the validation flag, for labeled test conditions. Real sources need a source-specific validator registered through `make_algorithm(..., validators={(source_id, modality): callable})`; it must return the literal boolean True. Exceptions fail closed. A deployment must define and evaluate that validation against independent cues, quality checks and known failure cases. Merely setting a flag in real inference metadata does not authorize a fast track.

`MeasuredQuality` maps caller-supplied, normalized measured factors to a product; missing factors return no quality rather than invented measurements. Configure factor names and supply measured values from authorized adapters. The laboratory's quality values remain synthetic. No code estimates sharpness, clipping or SNR from nonexistent hardware.

Configuration is opt-in and experimental. Hardware integration remains pending. A low indication is not a declaration that an area is safe. The operational human review process, retention and authorization policies remain the maintainer's responsibility.

```mermaid
flowchart TD
    I[New incident update] --> U{Usable fresh associated evidence?}
    U -- No --> N[UNKNOWN; no zero insertion]
    U -- Yes --> E[Calculate E, coverage and elapsed-time S]
    E --> O{Source-validated strong evidence?}
    O -- Yes --> R[URGENT_REVIEW; request human verification]
    O -- No --> C{Coverage sufficient?}
    C -- No --> N
    C -- Yes --> P[Apply bands, persistence and hysteresis]
    P --> A{Review band?}
    A -- Yes --> H[Human review; cooldown deduplication]
    A -- No --> L[Observation or low indication; recovery when applicable]
```

Use a new output path for each run; result files are not overwritten:

```powershell
.\.venv-ai\Scripts\python.exe -m kresna fusion simulate --seed 2026 --output artifacts/fusion/input.json
.\.venv-ai\Scripts\python.exe -m kresna fusion compare --seed 2026 --output artifacts/fusion/comparison-new --plots
.\.venv-ai\Scripts\python.exe -m kresna fusion benchmark --seed 2026 --output artifacts/fusion/benchmark-new
.\.venv-ai\Scripts\python.exe -m kresna fusion evaluate --input artifacts/fusion/input.json --output artifacts/fusion/evaluation-new
.\.venv-ai\Scripts\python.exe -m kresna fusion ablation --seed 2026 --output artifacts/fusion/ablation-new
.\.venv-ai\Scripts\python.exe -m kresna fusion sweep --grid grid.json --output artifacts/fusion/sweep-new
```

`simulate` supports CSV, JSON or JSONL suffixes. These formats carry scenario envelopes, observations and event annotations; they are not raw image/audio readers. `compare`, `benchmark` and `evaluate` share the evaluator so matching remains identical. `--scenario S06,S09` selects scenarios; `--algorithms M2,M5,M7` selects methods. `--config` accepts JSON containing FusionConfig fields or an experimental fusion section. A sweep grid is a JSON object mapping a configuration field to candidate values, for example `{"tau":[0.5,1.0,2.0],"persistence":[0.0,0.5]}`. Optional plots use matplotlib; the fusion engine itself uses the standard library.

Each result includes algorithm/version, incident/time, raw scores, accepted reliability, effective weights, coverage, instantaneous and temporal scores, decision, missing reasons, association uncertainty, override, notification and verification flags, explanations and update latency. For max/noisy-OR/logistic, linear effective weights are empty because they would misrepresent the method. Raw scores may include rejected observations; inspect missing reasons before interpreting them.

See [formulation](MATHEMATICAL_FORMULATION.md), [protocol](EXPERIMENT_PROTOCOL.md), [limitations](LIMITATIONS.md) and [merge readiness](MERGE_READINESS.md).
