"""Closed-form synthetic scoring examples and performance export."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from kresna.benchmark import Benchmark
from kresna.evaluate import evaluate


def sample(t, state='NORMAL', posture='STANDING', aspect=.5, signals=()):
    return {'time': t, 'ready_time': t + .125,
            'people': [{'id': 'x', 'state': state, 'posture': posture, 'aspect': aspect,
                        'signals': dict.fromkeys(signals, .8)}]}


def test_baselines_one_to_one_and_latency():
    labels = {'duration_s': 1800, 'events': [
        {'id': 'x', 'type': 'FALL', 'start': 2, 'end': 7},
        {'id': 'y', 'type': 'FALL', 'start': 5, 'end': 8}]}
    rows = [sample(0, aspect=2), sample(2, posture='LYING_DOWN', aspect=2),
            sample(3, 'ALERT_CANDIDATE', 'LYING_DOWN', 2, ['POSSIBLE_FALL']),
            sample(3.2, 'ALERT_CANDIDATE'), sample(4), sample(5, 'ALERT_CANDIDATE')]
    scores = evaluate(rows, labels)['results']
    result = scores['temporal_pose']
    assert result['frame_confusion_matrix'] == dict(tp=3, fn=3, fp=0, tn=1)
    assert result['tp'] == result['fn'] == result['fp'] == 1
    assert result['precision'] == result['recall'] == result['f1'] == .5
    assert result['false_negative_rate'] == .5
    assert result['mean_ttfa_s'] == 1.125
    assert result['false_positives_per_hour'] == 2
    assert scores['box_only']['fp'] == 1
    assert scores['single_pose']['fp'] == 0
    assert scores['single_pose']['mean_ttfa_s'] == .125
    assert scores['early_fall_signal']['tp'] == 1


def test_negative_clip_and_distress():
    kind = 'POSSIBLE_DISTRESS_GESTURE'
    labels = {'duration_s': 10, 'events': [{'id': 'x', 'start': 1, 'end': 2, 'type': kind}]}
    scores = evaluate([sample(1, signals=[kind])], labels)['results']
    assert scores[kind]['f1'] == 1
    assert scores['temporal_pose']['recall'] is None
    assert scores['temporal_pose']['mean_ttfa_s'] is None


def test_reject_bad_annotations_or_time():
    label = {'id': 'x', 'type': 'FALL', 'start': 2, 'end': 3}
    for data, events in [([sample(1), sample(1)], []), ([sample(1)], [label, label]),
                         ([], []), ([sample(float('nan'))], []), ([sample(4)], [])]:
        with pytest.raises(ValueError):
            evaluate(data, {'duration_s': 3, 'events': events})


def test_research_cli(tmp_path):
    frames, output = tmp_path / 'frames.jsonl', tmp_path / 'evaluation.json'
    frames.write_text(json.dumps(sample(1)))
    command = [sys.executable, '-m', 'kresna.evaluate', str(frames),
               'annotations.example.json', '--output', str(output)]
    subprocess.run(command, cwd=Path(__file__).resolve().parents[1], check=True)
    assert json.loads(output.read_text())['results']['box_only']['fn'] == 1


def test_benchmark_metrics_and_no_clobber(tmp_path):
    path = tmp_path / 'performance.json'
    benchmark = Benchmark()
    for i in range(1, 21):
        benchmark.sample(i / 10, i)
    benchmark.finish(path, 2, 25, [.5])
    report = json.loads(path.read_text())
    assert report['capture_fps'] == 12.5
    assert report['processing_fps'] == 10
    assert report['frame_drop_rate'] == .2
    assert report['mean_inference_ms'] == 10.5
    assert report['p95_inference_ms'] == 19
    assert report['reconnection_s'] == [.5]
    with pytest.raises(FileExistsError):
        benchmark.finish(path, 2, 25, [])
