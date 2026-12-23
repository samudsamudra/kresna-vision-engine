import json
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from kresna.config import ConfigurationError
from kresna.events import Events, review


def track(i=1, x=25, size=100):
    return SimpleNamespace(track_id=i, box=(x-1, 0, x+1, size))


def result(generation=1, state='POST_FALL_MONITORING', signals=None):
    return SimpleNamespace(generation=generation, state=state, posture='LYING_DOWN',
                           gesture='NONE', features={'hip_drop': .4},
                           signals={'POSSIBLE_FALL': .7} if signals is None else signals)


def step(events, t, x=25, size=100, session=1, **kwargs):
    return events.update(t, session, [track(x=x, size=size)], {1: result(**kwargs)}, size, size)


@pytest.fixture
def zones(tmp_path):
    path = tmp_path / 'zones.json'
    path.write_text(json.dumps({'zones': [
        dict(name=kind, kind=kind, points=[[0, 0], [r, 0], [r, 1], [0, 1]])
        for kind, r in [('monitor', .5), ('ignore', .1), ('observe', .8)]
    ]}))
    return path


def test_dwell_resolution_boundary_exit_and_ignore(zones):
    e = Events('C', zones)
    rows = step(e, 0, 50)
    assert [r['event_type'] for r in rows] == ['ZONE_ENTRY', 'ZONE_ENTRY', 'POSSIBLE_FALL']
    assert e.counts == dict(monitor=1, ignore=0, observe=1)
    assert not step(e, 1, 100, 200)
    assert e.dwell[1] == dict(monitor=1, observe=1)
    outside = step(e, 2, 70)
    assert outside[0]['event_type'] == 'ZONE_EXIT'
    assert outside[0]['event_id'] == rows[0]['event_id']
    assert outside[0]['duration_s'] == 2
    assert outside[1]['reason'] == 'outside_monitor'
    masked = step(e, 3, 5)
    assert len(masked) == 1 and masked[0]['reason'] == 'ignored'
    assert e.counts == dict(monitor=0, ignore=1, observe=0)
    assert not step(e, 4, 5)
    assert not e.dwell


def test_lifecycle_and_jsonl(tmp_path):
    path = tmp_path / 'events.jsonl'
    e = Events('C', log_path=path, cooldown=2)
    opened, = step(e, 0)
    assert opened['sensor_availability'] == {'vision': True, 'audio': False}
    assert opened['human_review_status'] == 'PENDING'
    assert not step(e, .1)
    updated, = step(e, .2, state='ALERT_CANDIDATE')
    assert updated['status'] == 'UPDATED'
    closed, = step(e, .5, signals={})
    assert opened['event_id'] == updated['event_id'] == closed['event_id']
    assert closed['status'] == 'CLOSED'
    assert not step(e, 1)
    reopened, = step(e, 2.5)
    assert reopened['event_id'] != closed['event_id']
    final, = e.close(3)
    assert final['reason'] == 'stream_ended'
    assert not e.close(3)
    assert [json.loads(line) for line in path.read_text().splitlines()] == [
        opened, updated, closed, reopened, final]
    for unsafe in (path, tmp_path / '.env', tmp_path / 'event.jsonl:extra.jsonl'):
        with pytest.raises(ConfigurationError):
            Events('C', log_path=unsafe)


def test_occlusion_expiry_session_and_reuse(zones):
    e = Events('C', zones)
    step(e, 0)
    assert not e.update(.5, 1, [], {}, 100, 100)
    assert e.counts['monitor'] == 0
    assert not step(e, 1)
    expired = e.update(3., 1, [], {}, 100, 100)
    assert len(expired) == 3
    assert all(r['reason'] == 'expired' and r['duration_s'] == 1 for r in expired)
    assert not any(r['event_type'] == 'ZONE_EXIT' for r in expired)
    step(e, 4)
    reused = step(e, 4.1, generation=2)
    assert len(reused) == 6 and reused[0]['reason'] == 'track_reused'
    fresh = step(e, 4.3, session=2)
    assert fresh[0]['session'] == 1 and fresh[-1]['session'] == 2
    assert fresh[0]['reason'] == 'session_changed'


def test_offline_review_is_separate(tmp_path):
    path, output = tmp_path / 'log.jsonl', tmp_path / 'review.jsonl'
    e = Events('C', log_path=path)
    opened, = step(e, 0)
    e.close(0)
    before = path.read_bytes()
    with pytest.raises(ConfigurationError):
        review(path, uuid4(), 'CONFIRMED', output)
    review(path, UUID(opened['event_id']), 'INCONCLUSIVE', output)
    assert path.read_bytes() == before
    assert json.loads(output.read_text())['human_review_status'] == 'INCONCLUSIVE'


def test_multiple_tracks_and_signals(zones):
    e = Events('C', zones)
    signals = {'PROLONGED_IMMOBILITY': .95, 'POSSIBLE_DISTRESS_GESTURE': .75}
    records = e.update(0, 4, [track(), track(), track(None), track(2)],
                       {1: result(), 2: result(2, signals=signals)}, 100, 100)
    assert e.counts['monitor'] == 2
    assert len(records) == 7
    assert {r['event_type'] for r in records if r['tracking_id'] == 2} == {'ZONE_ENTRY', *signals}


@pytest.mark.parametrize('points', [
    [[0, 0], [1, 0], [1, 1.1]],
    [[0, 0], [1, 0], [.5, 0]],
    [[0, 0], [1, 1], [0, 1], [.8, 0]],
    [[0, 0], [1, 0], [float('nan'), 1]],
])
def test_invalid_polygon(zones, points):
    zones.write_text(json.dumps({'zones': [dict(name='Z', kind='monitor', points=points)]}))
    with pytest.raises(ConfigurationError):
        Events('C', zones)
