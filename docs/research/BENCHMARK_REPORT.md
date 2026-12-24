# Fusion benchmark report

Research classification: synthetic proof-of-concept validation only. Real emergency recognition effectiveness and hardware fusion integration are unverified.

The laboratory produces reproducible comparative and ablation JSON/CSV reports from S01-S25. Machine measurements must come from an executed run; this document does not substitute illustrative values for results. Result artifacts and measured metrics will be recorded after the implementation run.

M6 field performance is pending: no labeled independent training/validation/test recordings were provided. No coefficients are invented. The optional module provides recording-disjoint training and held-out calibration reporting.

Interpret recognition and TTFA together. A short TTFA among a few matched events can hide many misses. A high noisy-OR recall can coexist with costly false alarms. Low-coverage high normalized scores, source-validated single-channel spikes, wrong incident association and recovery delay warrant explicit review. Timings measure mathematical fusion only and exclude decoding, YOLO, audio inference and human verification.
