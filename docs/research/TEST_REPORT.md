# Fusion test report

The pre-change regression suite was executed by the parent engineering agent: **74 passed in 14.42 s** using `.venv-ai\Scripts\python.exe -m pytest -q`. This baseline covers existing application behavior and provides a comparison point; it does not establish post-change success.

Fusion tests exercise numeric/range validation, weights, missing versus zero, unavailable/expired sensors, low quality, zero denominator, exact baseline formulas, elapsed-time smoothing, variable intervals, replay/non-increasing timestamps, state reset, strong-evidence validation, persistence, hysteresis, cooldown, independent incidents, association and hierarchy. Logistic infrastructure tests should cover feature missing flags, model serialization, calibration calculations and recording leakage rejection.

The final post-change full suite was executed by the parent engineering agent using `.venv-ai\Scripts\python.exe -m pytest -q`: **161 passed in 15.90 s** (74 existing tests, 80 fusion/logistic tests and 7 laboratory tests), after laboratory source revision `4a26bcc` and artifact commit `6ed95e4`. There were no test failures in that run. A focused logistic run also completed: **11 passed in 0.11 s**. Additional subsequent source changes require a fresh final run before maintainer approval.

Hardware tests are not included: no live CCTV capture, microphone, dispatch, recording collection or credential inspection is required for the mathematical laboratory. Optional logistic training was not executed because scikit-learn and a real labeled dataset were absent; the pure Python serialization, features, inference and calibration calculations were tested. These results do not establish recognition accuracy or hardware compatibility.
