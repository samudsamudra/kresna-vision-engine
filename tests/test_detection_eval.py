from collections import Counter, defaultdict
import json
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from kresna import detection_eval as det


def test_detection_matching_boundary_duplicate_and_wrong_class():
    counts = defaultdict(Counter)
    truth = [[0, 0, 20, 20, 0], [50, 50, 82, 82, 2]]
    preds = [(0, 0, 20, 20, .7, 0), (0, 0, 20, 10, .9, 0), (50, 50, 82, 82, .9, 1)]
    det.score_frame(counts, truth, preds, .5)
    p = det.metrics(counts[0])
    assert p['mean_matched_iou'] == .5
    assert p['small_recall'] == p['recall'] == 1
    assert p['precision'] == .5 and p['f1'] == pytest.approx(2/3)
    assert det.metrics(counts[1])['fp'] == 1
    assert det.metrics(counts[2])['fn'] == 1
    assert det.metrics(counts[2])['small_recall'] is None


def test_controlled_variants():
    im = np.zeros((12, 16, 3), np.uint8)
    im[:, 8] = 200
    assert det.transform(im, 'low_light').max() == 70
    blurred = det.transform(im, 'motion_blur')
    assert blurred.shape == im.shape and np.count_nonzero(blurred[0, :, 0]) == 11
    assert det.transform(im, 'clean').max() == 200


@pytest.fixture
def manifest(tmp_path):
    cv2.imwrite(str(tmp_path / 'frame.png'), np.zeros((48, 48, 3), np.uint8))
    src = tmp_path / 'frames.json'
    rows = [{'file': 'frame.png', 'sequence': 'a', 'time': i, 'boxes': [[1, 2, 20, 30, 0]]}
            for i in range(2)]
    src.write_text(json.dumps({'images': rows + [{'file': 'frame.png', 'boxes': []}]}))
    return src


def test_manifest_rejects_bad_box_and_reversed_time(manifest):
    data = json.loads(manifest.read_text())
    for change in [{'time': 0}, {'boxes': [[0, 0, 49, 48, 0]]}, {'file': '../frame.png'}]:
        row = data['images'][1]
        data['images'][1] = {**row, **change}
        manifest.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            list(det.images(manifest, None))
        data['images'][1] = row


def test_exclusive_sweep_and_resets(manifest, monkeypatch):
    resets = []

    class Model:
        device_label = 'CPU'

        def __init__(self, config, strategy, tile, overlap, **kwargs):
            self.conf = config.conf
            assert config.classes == (0,)

        def reset(self):
            resets.append(True)

        def process(self, packet, render):
            assert not render
            preds = [(1, 2, 20, 30, .33, 0)] if self.conf <= .33 else []
            return SimpleNamespace(elapsed_ms=packet.sequence, detections=preds, passes=1)

    model, out = manifest.with_suffix('.pt'), manifest.with_name('output.json')
    model.touch()
    monkeypatch.setitem(sys.modules, 'kresna.sight', SimpleNamespace(Sight=Model))
    monkeypatch.setattr(sys, 'argv', ['eval', str(manifest), '--output', str(out),
                                      '--model', str(model), '--classes', '0', '--conf', '.2', '.4'])
    det.main()
    results = json.loads(out.read_text())['results']
    assert len(results) == 18 and len(resets) == 54
    assert results[0]['micro']['fp'] == 1
    assert results[0]['micro']['tp'] == results[0]['mean_ms'] == 2
    assert results[-1]['micro']['fn'] == 2 and results[-1]['p95_ms'] == 3
    with pytest.raises(SystemExit):
        det.main()
    assert json.loads(out.read_text())['results'] == results
