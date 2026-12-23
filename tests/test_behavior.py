"""COCO-17 fixtures in a synthetic pixel plane; no camera or weights required."""
import pytest

from kresna.behavior import Pose, Behavior


def person(label='stand', ident=1, dx=0, scale=1, conf=.95, hidden=(), arms=()):
    skeleton = {
        'stand': ((90, 40), (90, 100), (90, 150), (90, 200)),
        'sit': ((90, 90), (90, 150), (140, 150), (140, 200)),
        'crouch': ((90, 110), (90, 170), (130, 145), (110, 200)),
        'bend': ((145, 85), (90, 100), (90, 150), (90, 200)),
        'down': ((150, 175), (90, 175), (45, 175), (5, 175)),
        'tilt': ((135, 100), (90, 140), (90, 170), (90, 200)),
    }
    shoulder, hip, knee, ankle = skeleton[label]
    coords = [(90, 20)]*5
    for x, y in (shoulder, (90, 70), (90, 92), hip, knee, ankle):
        coords.extend([(x-6, y), (x+6, y)])
    for side, swing in enumerate(arms):
        coords[7+side] = (90, 25)
        coords[9+side] = (90+swing, 5)
    box = (0, 140, 185, 210) if label == 'down' else (50, 0, 155, 210)
    return Pose(ident, tuple((v+(dx if i%2 == 0 else 0))*scale for i,v in enumerate(box)),
                tuple(((x+dx)*scale, y*scale, 0 if i in hidden else conf)
                      for i,(x,y) in enumerate(coords)))


def test_tc001_walk():
    b = Behavior()
    for i in range(30):
        a = b.update(i*.1, 1, [person(dx=4*i)])[1]
        assert a.state == 'NORMAL' and not a.signals
    assert a.features['moving_s'] > 2


@pytest.mark.parametrize('label,expected', [('stand','STANDING'), ('sit','SITTING'),
                                            ('bend','BENDING'), ('crouch','CROUCHING')])
@pytest.mark.parametrize('scale', [.5, 1, 3])
def test_tc002_003_004_geometry(label, expected, scale):
    assert Behavior().update(0, 1, [person(label, scale=scale)])[1].posture == expected


def test_tc005_controlled_descent():
    b = Behavior()
    for i, label in enumerate(['stand']*4+['sit']*16+['down']*70):
        a = b.update(i*.1, 1, [person(label)])[1]
        assert not a.signals
    assert a.posture == 'LYING_DOWN'


def test_tc006_transition_and_recovery():
    b = Behavior()
    samples = ['stand', 'tilt', 'down', 'down', 'stand']
    states = [b.update(i*.2, 1, [person(label)])[1] for i, label in enumerate(samples)]
    assert [a.state for a in states] == ['NORMAL','UNSTABLE','POSSIBLE_FALL','POSSIBLE_FALL','RECOVERED']
    assert all(not a.signals for a in states)


@pytest.mark.parametrize('fps', [3, 8, 15, 30])
def test_tc007_014_immobility(fps):
    b = Behavior()
    b.update(0, 1, [person()])
    first = {}
    for i in range(7*fps):
        a = b.update(.3+i/fps, 1, [person('down')])[1]
        for key in [a.state, *a.signals]:
            first.setdefault(key, i/fps)
    assert .45 <= first['POST_FALL_MONITORING'] <= .45+1/fps
    assert 2 <= first['ALERT_CANDIDATE'] < 3
    assert 5 <= first['PROLONGED_IMMOBILITY'] < 6
    assert a.signals.keys() == {'POSSIBLE_FALL','PROLONGED_IMMOBILITY'}


def test_tc008_009_waving():
    b = Behavior()
    assert b.update(0, 1, [person(arms=(0, 0))])[1].gesture == 'BOTH_HANDS_RAISED'
    for i in range(7):
        a = b.update(.2+i*.22, 1, [person(arms=(25*(-1)**i,))])[1]
        if i == 0:
            assert a.gesture == 'SINGLE_HAND_RAISED'
        if i == 3:
            assert a.gesture == 'WAVING' and not a.signals
    assert 'POSSIBLE_DISTRESS_GESTURE' in a.signals
    assert not b.update(1.8, 1, [person()])[1].signals


def test_tc010_013_occlusion_and_unreliable_points():
    for pose in [person(hidden=(11,12)), person(conf=.24), Pose(1,(0,0,1,1),())]:
        a = Behavior().update(0, 1, [pose])[1]
        assert a.state == a.posture == 'UNKNOWN' and not a.signals
    b = Behavior()
    for i in (0, 1):
        assert b.update(i*.2, 1, [person(hidden=range(i,17,2))])[1].posture == 'STANDING'


def test_tc011_multiple():
    b = Behavior()
    b.update(0, 1, [person(), person('sit', 2)])
    a = b.update(.3, 1, [person('down'), person('sit',2), person(ident=None)])
    assert set(a) == {1,2} and a[1].state == 'POSSIBLE_FALL' and a[2].state == 'NORMAL'


def test_unknown_interrupts_fall_evidence():
    b = Behavior()
    b.update(0, 1, [person()])
    b.update(.15, 1, [person(hidden=(11,12))])
    for i in range(40):
        a = b.update(.3 + i*.1, 1, [person('down')])[1]
        assert a.state == 'NORMAL' and not a.signals


def test_tc015_reset():
    b = Behavior()
    prev = b.update(0, 1, [person()])[1]
    assert not b.update(2.1, 1, [])
    for t, session, dx in [(2.2,1,0), (2.4,2,0), (2.6,2,500)]:
        a = b.update(t, session, [person('down',dx=dx)])[1]
        assert a.generation != prev.generation and len(a.trail) == 1 and not a.signals
        prev = a
    assert len(b.update(3.4, 2, [person(dx=500)])[1].trail) == 1


@pytest.mark.parametrize('kwargs', [dict(sos_turns=1), dict(drop=float('nan')), dict(min_conf=1.1)])
def test_config(kwargs):
    with pytest.raises(ValueError):
        Behavior(**kwargs)
