"""Offline event matching on identical, anonymized frame observations."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean


def number(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError('Expected finite nonnegative number')
    return value


def ratio(a, b):
    return a / b if b else None


class Scorer:
    def __init__(self, windows):
        self.windows = windows
        self.matched = set()
        self.last_positive = {}
        self.delays = []
        self.false_positives = 0
        self.matrix = Counter(tp=0, fp=0, fn=0, tn=0)

    def step(self, t, ready, people, positive, merge_s):
        truth = {track: i for i, (track, start, end) in enumerate(self.windows)
                 if start <= t < end}
        for track in people.keys() | truth.keys():
            expected = track in truth
            predicted = track in positive
            self.matrix[('t' if expected == predicted else 'f') + ('p' if predicted else 'n')] += 1
            if not predicted:
                continue
            previous = self.last_positive.get(track)
            self.last_positive[track] = t
            if previous is not None and t - previous <= merge_s:
                continue
            if not expected or truth[track] in self.matched:
                self.false_positives += 1
                continue
            i = truth[track]
            self.matched.add(i)
            self.delays.append(ready - self.windows[i][1])

    def report(self, duration):
        tp, fp = len(self.matched), self.false_positives
        fn = len(self.windows) - tp
        return dict(tp=tp, fp=fp, fn=fn, precision=ratio(tp, tp + fp),
                    recall=ratio(tp, tp + fn), f1=ratio(2*tp, 2*tp + fp + fn),
                    false_positives_per_hour=fp * 3600 / duration,
                    false_negative_rate=ratio(fn, tp + fn), ttfa_s=self.delays,
                    mean_ttfa_s=mean(self.delays) if tp else None,
                    frame_confusion_matrix=self.matrix)


def evaluate(rows, annotations, aspect=1.2, merge_s=1.0):
    duration = number(annotations['duration_s'])
    if not duration or not number(aspect) or not number(merge_s):
        raise ValueError('Duration, aspect and merge gap must be positive')
    types = {'FALL', 'POSSIBLE_DISTRESS_GESTURE', 'PROLONGED_IMMOBILITY'}
    negatives = set(annotations.get('negative_types', []))
    if not negatives <= types:
        raise ValueError('Unknown negative event class')
    windows = {name: [] for name in types}
    for item in annotations['events']:
        group = windows[item['type']]
        track, start, end = item['id'], number(item['start']), number(item['end'])
        if not isinstance(track, str) or not track or not start < end <= duration:
            raise ValueError('Invalid annotation')
        if any(track == uid and a < end and start < b for uid, a, b in group):
            raise ValueError('Overlapping annotations for the same track and type')
        group.append((track, start, end))

    if any(windows[kind] for kind in negatives):
        raise ValueError('Positive event in a negative class')
    tests = {
        'box_only': ('FALL', lambda p: number(p['aspect']) >= aspect),
        'single_pose': ('FALL', lambda p: p['posture'] == 'LYING_DOWN'),
        'temporal_pose': ('FALL', lambda p: p['state'] == 'ALERT_CANDIDATE'),
        'early_fall_signal': ('FALL', lambda p: 'POSSIBLE_FALL' in p['signals']),
    }
    for kind in sorted(types - {'FALL'}):
        if windows[kind] or kind in negatives:
            tests[kind] = (kind, lambda p, k=kind: k in p['signals'])
    scores = {name: Scorer(windows[kind]) for name, (kind, _) in tests.items()}
    previous = -1
    first = largest_gap = 0.
    count = ready_count = 0
    for row in rows:
        t = number(row['time'])
        ready = number(row.get('ready_time', t))
        if not previous < t <= duration or ready < t:
            raise ValueError('Check timestamp sequence and annotated duration')
        if not count:
            first = t
        else:
            largest_gap = max(largest_gap, t - previous)
        previous = t
        count += 1
        ready_count += int('ready_time' in row)
        if not isinstance(row['people'], list) or any(
            not isinstance(p['signals'], dict) or not isinstance(p['state'], str)
            or not isinstance(p['posture'], str) for p in row['people']
        ):
            raise ValueError('Invalid frame schema')
        people = {p['id']: p for p in row['people']}
        if (len(people) != len(row['people'])
                or any(not isinstance(uid, str) or not uid for uid in people)):
            raise ValueError('Duplicate or invalid track')
        for name, (_, test) in tests.items():
            positive = {uid for uid, person in people.items() if test(person)}
            scores[name].step(t, ready, people, positive, merge_s)
    if not count or ready_count not in (0, count):
        raise ValueError('Empty observations or inconsistent clock')
    return dict(duration_s=duration, frames=count, aspect=aspect, merge_s=merge_s,
                first_frame_s=first, last_frame_s=previous, max_interframe_gap_s=largest_gap,
                ttfa_clock='ready_time' if ready_count else 'time',
                results={name: score.report(duration) for name, score in scores.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', type=Path)
    parser.add_argument('annotations', type=Path)
    parser.add_argument('--aspect', type=float, default=1.2)
    parser.add_argument('--merge-s', type=float, default=1.0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        truth = json.loads(args.annotations.read_text(encoding='utf-8-sig'))
        with args.frames.open(encoding='utf-8-sig') as stream:
            report = evaluate((json.loads(line) for line in stream), truth, args.aspect, args.merge_s)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, allow_nan=False, indent=2)
    except (KeyError, OSError, TypeError, ValueError, OverflowError):
        parser.error('Check JSON schema, timestamps, input files and unused output filename.')


if __name__ == '__main__':
    main()
