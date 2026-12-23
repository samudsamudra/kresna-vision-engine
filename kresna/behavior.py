"""Per-track geometry and temporal heuristics. No model, image or I/O dependency."""
from collections import deque
from dataclasses import dataclass, field
from math import acos, atan2, degrees, dist, exp, isfinite
from statistics import mean


@dataclass(frozen=True)
class Pose:
    track_id: int | None
    box: tuple[float, float, float, float]
    points: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class Analysis:
    posture: str
    state: str
    gesture: str
    score: float
    features: dict
    trail: tuple
    signals: dict[str, float]
    generation: int


@dataclass(frozen=True)
class Settings:
    min_conf: float = .5
    window_s: float = 6.
    expiry_s: float = 2.
    gap_s: float = .6
    fall_s: float = 1.
    drop: float = .52
    tilt: float = 50.
    monitor_s: float = .45
    alert_s: float = 2.
    still_s: float = 5.
    still_speed: float = .2
    wave_span: float = .42
    wave_s: float = 3.
    sos_turns: int = 5
    sos_s: float = 1.

    def __post_init__(self):
        if (any(type(v) not in (int, float) or not isfinite(v) or v <= 0
                for v in vars(self).values()) or self.min_conf > 1 or self.tilt > 90
                or self.window_s < max(self.fall_s, self.wave_s)
                or self.gap_s > self.expiry_s or self.sos_s > self.wave_s
                or type(self.sos_turns) is not int or self.sos_turns < 3):
            raise ValueError("Invalid behavioral thresholds")


@dataclass
class Sample:
    t: float
    center: tuple
    aspect: float
    joints: dict
    reliability: float
    posture: str = 'UNKNOWN'
    hip: tuple | None = None
    scale: float = 0.
    tilt: float | None = None
    knee: float | None = None
    speed: float = 0.
    acceleration: float = 0.


def _mid(points):
    return tuple(mean(axis) for axis in zip(*points))


def _angle(a, b, c):
    ab, bc = dist(a, b), dist(b, c)
    if min(ab, bc) < 2:
        return None
    cos = (ab**2 + bc**2 - dist(a, c)**2) / (2 * ab * bc)
    return degrees(acos(min(1., max(-1., cos))))


def _sample(t, pose, threshold):
    x1, y1, x2, y2 = pose.box
    if not all(map(isfinite, pose.box)) or x2 <= x1 or y2 <= y1:
        return Sample(t, (0., 0.), 0., {}, 0.)
    joints = {i: (x, y) for i, (x, y, c) in enumerate(pose.points[:17])
              if threshold <= c <= 1 and isfinite(x) and isfinite(y)}
    quality = sum(pose.points[i][2] for i in joints if i in (5, 6, 11, 12, 13, 14, 15, 16)) / 8
    s = Sample(t, ((x1+x2)/2, (y1+y2)/2), (x2-x1)/(y2-y1), joints, quality)
    sides = [i for i in (0, 1) if 5+i in joints and 11+i in joints]
    if not sides:
        return s
    shoulder = _mid([joints[5+i] for i in sides])
    s.hip = _mid([joints[11+i] for i in sides])
    s.scale = dist(shoulder, s.hip)
    if s.scale < 4:
        return s
    dx, dy = shoulder[0]-s.hip[0], s.hip[1]-shoulder[1]
    s.tilt = degrees(atan2(abs(dx), abs(dy)))
    legs = []
    for i in sides:
        if 13+i in joints and 15+i in joints:
            hip, knee, ankle = (joints[k+i] for k in (11, 13, 15))
            angle = _angle(hip, knee, ankle)
            if angle is not None:
                legs.append((angle, (knee[1]-hip[1])/s.scale, (ankle[1]-hip[1])/s.scale))
    if not legs:
        return s
    s.knee, thigh, height = map(mean, zip(*legs))
    if s.tilt >= 65 and s.aspect >= 1.18 and abs(height) < .85:
        s.posture = 'LYING_DOWN'
    elif s.tilt >= 40 and height > .85 and s.knee >= 125:
        s.posture = 'BENDING'
    elif dy > 0 and s.tilt < 40 and s.aspect < 1.15:
        if s.knee >= 150 and height >= 1.05 and thigh > .32:
            s.posture = 'STANDING'
        elif s.knee < 100 and 0 < height < .68:
            s.posture = 'CROUCHING'
        elif 65 <= s.knee < 145 and abs(thigh) < .43 and height >= .68:
            s.posture = 'SITTING'
    return s


def _wrist(s, side):
    p = s.joints
    if s.scale < 4 or not all(i+side in p for i in (5, 7, 9)):
        return None
    shoulder, elbow, wrist = (p[i+side] for i in (5, 7, 9))
    if wrist[1] < shoulder[1] - .2*s.scale and wrist[1] < elbow[1] and elbow[1] < shoulder[1]+.15*s.scale:
        return (wrist[0]-shoulder[0])/s.scale
    return None


def _gesture(history, cfg):
    # Count full amplitude reversals on the same continuously raised arm.
    raised = turns = 0
    sos = False
    for side in (0, 1):
        series = []
        for sample in reversed(history):
            x = _wrist(sample, side)
            if x is None or history[-1].t - sample.t > cfg.wave_s:
                break
            series.append((sample.t, x))
        if not series:
            continue
        raised += 1
        start, high = series.pop()
        low = high
        direction = count = 0
        last_turn = start
        for t, x in reversed(series):
            low, high = min(low, x), max(high, x)
            if high-low < cfg.wave_span:
                continue
            if direction <= 0 and x-low >= cfg.wave_span:
                new = 1
            elif direction >= 0 and high-x >= cfg.wave_span:
                new = -1
            else:
                continue
            count += int(direction != 0)
            last_turn = t
            direction, low, high = new, x, x
        turns = max(turns, count)
        if count >= cfg.sos_turns and last_turn-start >= cfg.sos_s and history[-1].t-last_turn <= cfg.gap_s:
            sos = True
    if sos:
        return 'DISTRESS_LIKE_WAVING', turns
    if turns >= 2:
        return 'WAVING', turns
    return ('NONE', 'SINGLE_HAND_RAISED', 'BOTH_HANDS_RAISED')[raised], turns


@dataclass
class Track:
    generation: int
    history: deque = field(default_factory=lambda: deque(maxlen=1024))
    onset: float | None = None
    still: float = 0.
    moving: float = 0.
    drop: float = 0.
    rotation: float = 0.

    def motion(self, s, cfg):
        if not self.history or s.posture == 'UNKNOWN' or self.history[-1].posture == 'UNKNOWN':
            self.still = self.moving = 0.
            return
        prev = self.history[-1]
        dt = s.t - prev.t
        # Short baseline dampens high-FPS jitter; motion includes limbs as well as hips.
        ref = prev
        for sample in reversed(self.history):
            if sample.posture == 'UNKNOWN':
                break
            ref = sample
            if s.t - ref.t >= .18:
                break
        common = s.joints.keys() & ref.joints.keys()
        limb = mean(dist(s.joints[i], ref.joints[i]) for i in common) if common else 0.
        delta = max(dist(s.hip, ref.hip), limb)
        rate = delta / ref.scale / (s.t - ref.t)
        s.speed = prev.speed + (1-exp(-dt/.12)) * (rate-prev.speed)
        s.acceleration = (s.speed-prev.speed)/dt
        if s.speed <= cfg.still_speed:
            self.still += dt
            self.moving = 0.
        else:
            self.moving += dt
            self.still = 0.

    def fall(self, s, cfg):
        if s.posture == 'UNKNOWN':
            self.onset = None
            self.drop = self.rotation = 0.
            return 'UNKNOWN'
        if self.onset is not None:
            if s.posture != 'LYING_DOWN':
                self.onset = None
                return 'RECOVERED'
            elapsed = s.t-self.onset
            if elapsed < cfg.monitor_s:
                return 'POSSIBLE_FALL'
            if self.still >= cfg.alert_s:
                return 'ALERT_CANDIDATE'
            return 'POST_FALL_MONITORING'
        self.drop = self.rotation = 0.
        for ref in reversed(self.history):
            if ref.posture == 'UNKNOWN':
                break
            if ref.posture != 'STANDING' or s.t-ref.t > cfg.fall_s or ref.t == s.t:
                continue
            self.drop = (s.hip[1]-ref.hip[1])/ref.scale
            self.rotation = s.tilt-ref.tilt
            if min(s.reliability, ref.reliability) < .42:
                continue
            if (self.drop >= cfg.drop and self.rotation >= cfg.tilt
                    and s.aspect >= ref.aspect*1.4 and s.posture == 'LYING_DOWN'):
                self.onset = s.t
                self.still = 0.
                return 'POSSIBLE_FALL'
            if self.drop >= cfg.drop*.6 and self.rotation >= cfg.tilt*.55:
                return 'UNSTABLE'
        return 'NORMAL'

    def analyze(self, s, cfg):
        while self.history and s.t-self.history[0].t > cfg.window_s:
            self.history.popleft()
        self.motion(s, cfg)
        self.history.append(s)
        state = self.fall(s, cfg)
        gesture, turns = _gesture(self.history, cfg)
        signals = {}
        score = {'UNSTABLE': .3, 'POSSIBLE_FALL': .55, 'POST_FALL_MONITORING': .7,
                 'ALERT_CANDIDATE': .9}.get(state, 0.)
        if state in ('POST_FALL_MONITORING', 'ALERT_CANDIDATE'):
            signals['POSSIBLE_FALL'] = score
            if self.still >= cfg.still_s:
                signals['PROLONGED_IMMOBILITY'] = .95
        if gesture == 'DISTRESS_LIKE_WAVING':
            signals['POSSIBLE_DISTRESS_GESTURE'] = .75
        features = dict(aspect=s.aspect, tilt_deg=s.tilt, knee_deg=s.knee,
                        hip_drop=self.drop, rotation_deg=self.rotation,
                        speed=s.speed, acceleration=s.acceleration,
                        moving_s=self.moving, still_s=self.still, reliability=s.reliability,
                        lying_after_fall_s=s.t-self.onset if self.onset is not None else 0.,
                        wave_turns=turns)
        return Analysis(s.posture, state, gesture, max([score, *signals.values()]), features,
                        tuple(h.center for h in self.history), signals, self.generation)


class Behavior:
    def __init__(self, **thresholds):
        self.cfg = Settings(**thresholds)
        self.generation = 0
        self.reset()

    def reset(self):
        self.session = None
        self.last = None
        self.tracks = {}

    def update(self, t: float, session: int, poses: list[Pose]) -> dict[int, Analysis]:
        if not isfinite(t):
            raise ValueError("Invalid timestamp")
        if self.session != session or (self.last is not None and t <= self.last):
            self.reset()
        self.session, self.last = session, t
        cfg = self.cfg
        self.tracks = {i: tr for i, tr in self.tracks.items() if t-tr.history[-1].t < cfg.expiry_s}
        results = {}
        for pose in poses:
            i = pose.track_id
            if i is None or i in results:
                continue
            s = _sample(t, pose, cfg.min_conf)
            tr = self.tracks.get(i)
            if tr:
                prev = tr.history[-1]
                if prev.scale >= 4 and dist(s.center, prev.center) > 4*prev.scale:
                    tr = None
                elif t-prev.t > cfg.gap_s:
                    tr = self.tracks[i] = Track(tr.generation)
            if tr is None:
                self.generation += 1
                tr = self.tracks[i] = Track(self.generation)
            results[i] = tr.analyze(s, cfg)
        return results
