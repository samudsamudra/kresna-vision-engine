# Fusion test report

The pre-change regression suite was executed by the parent engineering agent: **74 passed in 14.42 s** using `.venv-ai\Scripts\python.exe -m pytest -q`. This baseline covers existing application behavior and provides a comparison point; it does not establish post-change success.

Fusion tests exercise numeric/range validation, weights, missing versus zero, unavailable/expired sensors, low quality, zero denominator, exact baseline formulas, elapsed-time smoothing, variable intervals, replay/non-increasing timestamps, state reset, strong-evidence validation, persistence, hysteresis, cooldown, independent incidents, association and hierarchy. Logistic infrastructure tests should cover feature missing flags, model serialization, calibration calculations and recording leakage rejection.

Record the final command, test counts, failures and duration after the final run. Hardware tests are not included: no live CCTV capture, microphone, dispatch, recording collection or credential inspection is required for the mathematical laboratory.
