"""Predeclared incident/window matching and descriptive synthetic metrics."""
import math
import statistics
import time
import tracemalloc

from kresna.fusion import make_algorithm


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    at = (len(ordered) - 1) * fraction
    lo = int(at)
    return ordered[lo] + (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo]) * (at - lo)


def ratio(a, b):
    return a / b if b else None


def validate_annotations(scenario):
    if not math.isfinite(scenario.duration) or scenario.duration <= 0:
        raise ValueError('Scenario exposure must be positive and finite')
    incidents = {b.incident_id for b in scenario.bundles}
    if not incidents:
        raise ValueError('Scenario must contain observations')
    for incident in incidents:
        previous_end = -math.inf
        for event in sorted((e for e in scenario.events if e.incident_id == incident),
                            key=lambda e: e.start):
            if (not all(math.isfinite(x) for x in (event.start, event.end))
                    or not 0 <= event.start <= event.end <= scenario.duration
                    or event.start <= previous_end):
                raise ValueError('Event windows must be finite, nonoverlapping and inside exposure')
            previous_end = event.end
    if any(e.incident_id not in incidents for e in scenario.events):
        raise ValueError('Event annotation refers to an unknown incident')
    if any(not 0 <= b.timestamp <= scenario.duration for b in scenario.bundles):
        raise ValueError('Bundle timestamp outside declared exposure')


def evaluate(name, scenarios, config=None, trace=False, model=None):
    """Match emitted alerts to same incident and inclusive truth interval.

    Each truth event contributes one TP/FN. Each negative incident-recording is
    one TN/FP opportunity. Unmatched alerts are counted separately as false
    alarms, so pre/post-event errors on positive recordings remain visible.
    Repeated matched alerts count as duplicates, not additional true positives.
    """
    for scenario in scenarios:
        validate_annotations(scenario)
    tp = fn = fp = tn = false_alarms = duplicate = emitted = transitions = 0
    matched_escalations = matched_reminders = 0
    latencies, costs, recovery, rows, cases, per_scenario = [], [], [], [], [], []
    total_duration = 0.
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    tracemalloc.start()
    for scenario in scenarios:
        engine = make_algorithm(name, config, model=model) if model else make_algorithm(name, config)
        alerts, previous, incident_scores = {}, {}, {}
        notification_levels, notification_kinds = {}, {}
        states = {}
        before = (tp, fn, false_alarms)
        for bundle in scenario.bundles:
            started = time.perf_counter_ns()
            result = engine.update(bundle)
            costs.append((time.perf_counter_ns() - started) / 1e6)
            data = result.to_dict()
            incident = bundle.incident_id
            decision = data['decision']
            state = decision.value if hasattr(decision, 'value') else decision
            if incident in previous and previous[incident] != state:
                transitions += 1
            previous[incident] = state
            states.setdefault(incident, []).append((bundle.timestamp, state))
            score = data.get('temporal_score')
            incident_scores.setdefault(incident, []).append((bundle.timestamp, score))
            if data.get('alert_emitted', False):
                severity = 3 if state == 'URGENT_REVIEW' else 2
                previous_alert_level = notification_levels.get(incident)
                kind = ('initial' if previous_alert_level is None else
                        'escalation' if severity > previous_alert_level else 'reminder')
                notification_levels[incident] = max(previous_alert_level or 0, severity)
                notification_kinds[incident, bundle.timestamp] = kind
                alerts.setdefault(incident, []).append(bundle.timestamp)
                emitted += 1
            if trace:
                rows.append({'scenario_id': scenario.scenario_id, **data})
        incident_ids = {b.incident_id for b in scenario.bundles}
        total_duration += scenario.duration * len(incident_ids)
        for incident in incident_ids:
            truth = [e for e in scenario.events if e.incident_id == incident]
            notifications = alerts.get(incident, [])
            for event in truth:
                matches = [t for t in notifications if event.start <= t <= event.end]
                if matches:
                    tp += 1
                    latencies.append(matches[0] - event.start)
                    duplicate += max(0, len(matches) - 1)
                    matched_escalations += sum(notification_kinds[incident, t] == 'escalation'
                                               for t in matches[1:])
                    matched_reminders += sum(notification_kinds[incident, t] == 'reminder'
                                             for t in matches[1:])
                else:
                    fn += 1
                after = [t for t, state in states[incident]
                         if t > event.end and state in ('LOW_INDICATION', 'RESOLVED')]
                recovery.append(after[0] - event.end if after else None)
                peak = max((s for t, s in incident_scores[incident]
                            if event.start <= t <= event.end and s is not None), default=None)
                cases.append((1, peak))
            unmatched = [t for t in notifications if not any(e.start <= t <= e.end for e in truth)]
            false_alarms += len(unmatched)
            if not truth:
                fp += int(bool(notifications))
                tn += int(not notifications)
                cases.append((0, max((s for _, s in incident_scores[incident] if s is not None), default=None)))
        per_scenario.append({'scenario_id': scenario.scenario_id, 'name': scenario.name,
                             'true_positives': tp - before[0], 'missed_events': fn - before[1],
                             'false_alarms': false_alarms - before[2]})
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    cpu = time.process_time() - cpu_start
    elapsed = time.perf_counter() - wall_start
    precision = ratio(tp, tp + false_alarms)
    recall = ratio(tp, tp + fn)
    pr = []
    # This curve thresholds peak temporal score, independent of state-machine alerts.
    for i in range(21):
        threshold = i / 20
        ctp = sum(label and score is not None and score >= threshold for label, score in cases)
        cfp = sum(not label and score is not None and score >= threshold for label, score in cases)
        pr.append({'threshold': threshold, 'precision': ratio(ctp, ctp + cfp),
                   'recall': ratio(ctp, sum(label for label, _ in cases))})
    result = {
        'algorithm': name, 'synthetic_only': all(s.synthetic for s in scenarios),
        'event_confusion': {'tp': tp, 'fn': fn, 'negative_window_fp': fp, 'negative_window_tn': tn},
        'precision': precision, 'recall': recall,
        'f1': ratio(2 * tp, 2 * tp + false_alarms + fn),
        'false_positive_rate': ratio(fp, fp + tn), 'false_negative_rate': ratio(fn, tp + fn),
        'false_alarms': false_alarms, 'false_alarms_per_hour': ratio(false_alarms * 3600, total_duration),
        'ttfa_seconds': latencies, 'median_alert_latency_s': percentile(latencies, .5),
        'p95_alert_latency_s': percentile(latencies, .95), 'missed_event_rate': ratio(fn, tp + fn),
        'duplicate_alert_rate': ratio(duplicate, emitted), 'duplicate_alerts': duplicate,
        'matched_escalation_notifications': matched_escalations,
        'matched_reminder_notifications': matched_reminders,
        'state_transitions_per_minute': ratio(transitions * 60, total_duration),
        'median_recovery_s': percentile([r for r in recovery if r is not None], .5),
        'unrecovered_events': sum(r is None for r in recovery),
        'execution_mean_ms': statistics.mean(costs) if costs else None,
        'execution_p95_ms': percentile(costs, .95),
        'cpu_one_core_percent': ratio(cpu * 100, elapsed),
        'python_peak_traced_bytes': peak_memory, 'wall_seconds': elapsed,
        'recording_exposure_seconds': total_duration,
        'precision_recall_curve': pr, 'scenario_results': per_scenario,
    }
    if trace:
        result['trace'] = rows
    return result


def compare(scenarios, config=None, algorithms=None, trace=False, model=None):
    return [evaluate(name, scenarios, config, trace, model=model) for name in
            (algorithms or ['M0', 'M1', 'M2', 'M3', 'M4', 'M5', 'M7'])]
