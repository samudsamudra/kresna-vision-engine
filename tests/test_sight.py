"""Detector tests using generated tiles, including real SAHI coordinates and NMS."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kresna.capture import Frame
from kresna.config import Config, ConfigurationError
from kresna.sight import Sight, configure, parse_classes, ROAD


def fake(strategy, outputs, **settings):
    if strategy != 'single':
        pytest.importorskip('sahi')
    calls = []
    def predict(**kw):
        calls.append(kw)
        size = len(kw['source']) if isinstance(kw['source'],list) else 1
        return [NS(boxes=NS(data=NS(cpu=lambda rows=next(outputs): np.asarray(rows)))) for _ in range(size)]
    detector = NS(task='detect', predict=predict, names={0:'person', 2:'car'})
    config = Config('', webcam=0, fp16=True, classes=ROAD)
    return Sight(config, strategy, model_factory=lambda _: detector, device='cpu', **settings), calls


def packet(session=1):
    return Frame(1,session,0,np.zeros((160,300,3),np.uint8))


def test_sahi_offset_and_class_nms():
    engine, calls = fake('sahi', iter([[[155,40,180,70,.8,2]], [],
                                       [[15,40,40,70,.9,2],[15,40,40,70,.7,0]]]),
                         tile=160,overlap=.1)
    frame = packet()
    result = engine.process(frame)
    assert result.passes == 3 and result.persons == 1 and result.objects == 2
    assert result.detections[0] == (155,40,180,70,.9,2)
    assert result.image.any() and not frame.image.any()
    assert len(calls) == 2 and len(calls[1]['source']) == 2
    assert calls[1]['source'][0].shape == (160,160,3)
    assert calls[0]['classes'] == list(ROAD) and 'quantize' not in calls[0]


def test_adaptive_triggers_and_reset():
    small = [[1,1,6,6,.99,0]]
    weak = [[1,1,120,120,.30,0]]
    engine,calls = fake('adaptive', iter([[],[],[],small,[],weak,[],[],[],[],[]]), scan_interval=4)
    assert [engine.process(packet(),False).passes for _ in range(5)] == [2,1,2,2,2]
    assert engine.process(packet(2),False).passes == 2
    assert [x['imgsz'] for x in calls[:3]] == [640,1280,640]


def test_options_and_limits():
    config = Config('',webcam=0)
    cfg = configure(config,NS(model='custom.pt',imgsz=960,classes='0,2,2',conf=.12,iou=.55))
    assert (cfg.model,cfg.imgsz,cfg.classes,cfg.conf,cfg.iou) == ('custom.pt',960,(0,2),.12,.55)
    assert parse_classes('all') is None and parse_classes('road') == ROAD
    for bad in ('', '2,', '-1', 'person'):
        with pytest.raises(ConfigurationError):
            parse_classes(bad)
    for kw in (dict(overlap=1),dict(tile=0),dict(high_size=640),dict(merge_iou=0),dict(scan_interval=0)):
        with pytest.raises(ConfigurationError):
            Sight(config,'adaptive',**kw)


def test_single_pass_without_refinement():
    engine,calls = fake('single',iter([[]]))
    f = packet()
    assert engine.process(f,False).image is f.image and len(calls) == 1
