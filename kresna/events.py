"""Local behavioral episodes and normalized image zones. No video is retained."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
import re
from uuid import UUID, uuid4

from .config import ConfigurationError


def _cross(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _on_segment(a, b, p):
    return abs(_cross(a, b, p)) < 1e-12 and all(
        min(x, y) <= z <= max(x, y) for x, y, z in zip(a, b, p))


def _intersect(a, b, c, d):
    return (_on_segment(a, b, c) or _on_segment(a, b, d)
            or _on_segment(c, d, a) or _on_segment(c, d, b)
            or (_cross(a, b, c) * _cross(a, b, d) < 0
                and _cross(c, d, a) * _cross(c, d, b) < 0))


@dataclass(frozen=True)
class Zone:
    name: str
    kind: str
    points: tuple

    @property
    def edges(self):
        return zip(self.points, self.points[1:] + self.points[:1])

    def contains(self, point):
        x, y = point
        inside = False
        for a, b in self.edges:
            if _on_segment(a, b, point):
                return True
            if (a[1] > y) != (b[1] > y):
                if x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
                    inside = not inside
        return inside


def load_zones(path: Path | None) -> tuple[Zone, ...]:
    if path is None:
        return ()
    zones = {}
    try:
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        if set(data) != {'zones'} or not isinstance(data['zones'], list):
            raise ValueError
        for spec in data['zones']:
            if set(spec) != {'name', 'kind', 'points'}:
                raise ValueError
            name, kind = spec['name'], spec['kind']
            if (not re.fullmatch(r'[A-Za-z0-9_-]{1,40}', name) or name in zones
                    or kind not in ('ignore', 'monitor', 'observe')):
                raise ValueError
            points = tuple(tuple(p) for p in spec['points'])
            if (not 3 <= len(points) <= 128 or len(set(points)) != len(points)
                    or any(len(p) != 2 or any(type(v) not in (int, float)
                                              or not 0 <= v <= 1 for v in p) for p in points)):
                raise ValueError
            zone = Zone(name, kind, points)
            edges = list(zone.edges)
            if abs(sum(_cross((0, 0), a, b) for a, b in edges)) < 1e-10:
                raise ValueError
            for i, (a, b) in enumerate(edges):
                for j in range(i + 2, len(edges)):
                    if i == 0 and j == len(edges) - 1:
                        continue
                    if _intersect(a, b, *edges[j]):
                        raise ValueError
            zones[name] = zone
    except (OSError, TypeError, ValueError, KeyError, RecursionError):
        raise ConfigurationError('Invalid zone file. Check unique names, kinds and simple normalized polygons.') from None
    return tuple(zones.values())


@dataclass
class Episode:
    start: float
    score: float
    features: dict
    event_id: str = field(default_factory=lambda: str(uuid4()))


@dataclass
class Person:
    tracking_id: int
    generation: int
    last: float
    visits: dict[str, Episode] = field(default_factory=dict)
    alerts: dict[str, Episode] = field(default_factory=dict)
    cooldown_until: dict[str, float] = field(default_factory=dict)


def _local_jsonl(path, mode):
    try:
        if (path.suffix.lower() != '.jsonl' or path.as_posix().startswith('//')
                or path.resolve().as_posix().startswith('//')
                or any(':' in p for p in path.parts if p != path.anchor)):
            raise ValueError
        return path.open(mode, encoding='utf-8')
    except (ValueError, OSError):
        raise ConfigurationError('Use a local .jsonl file. Output filenames must be new.') from None


class Events:
    """One instance per camera. Updates accept monotonic seconds or video time."""

    def __init__(self, camera_id: str, zones_path: Path | None = None,
                 log_path: Path | None = None, cooldown: float = 10., expiry_s: float = 2.):
        if not (0 <= cooldown < float('inf') and 0 < expiry_s < float('inf')):
            raise ConfigurationError('Invalid event cooldown or track expiry.')
        self.camera_id = camera_id
        self.zones = load_zones(zones_path)
        self.monitors = {z.name for z in self.zones if z.kind == 'monitor'}
        self.cooldown, self.expiry_s = cooldown, expiry_s
        self.session = None
        self.people: dict[int, Person] = {}
        self.counts = dict.fromkeys((z.name for z in self.zones), 0)
        self.dwell: dict[int, dict[str, float]] = {}
        self._log = _local_jsonl(log_path, 'x') if log_path is not None else None

    def _record(self, person, episode, kind, status, t, reason=None):
        record = dict(event_id=episode.event_id, camera_id=self.camera_id,
                      session=self.session, tracking_id=person.tracking_id,
                      generation=person.generation, event_type=kind,
                      timestamp=datetime.now(timezone.utc).isoformat(), time_s=t,
                      duration_s=round(max(0., t - episode.start), 4),
                      indication_score=episode.score, features=episode.features,
                      sensor_availability={'vision': True, 'audio': False},
                      status=status, human_review_status='NOT_REQUIRED' if kind.startswith('ZONE_') else 'PENDING')
        if reason:
            record['reason'] = reason
        if self._log:
            self._log.write(json.dumps(record, allow_nan=False) + '\n')
            self._log.flush()
        return record

    def _finish(self, person, reason):
        # A lost track does not prove that the person crossed a boundary.
        records = [self._record(person, visit, 'ZONE_ENTRY', 'CLOSED', person.last, reason)
                   for visit in person.visits.values()]
        records.extend(self._record(person, episode, kind, 'CLOSED', person.last, reason)
                       for kind, episode in person.alerts.items())
        person.visits.clear()
        person.alerts.clear()
        return records

    def _observe(self, t, person, analysis, point):
        matched = [zone for zone in self.zones if zone.contains(point)]
        if any(z.kind == 'ignore' for z in matched):
            for zone in matched:
                if zone.kind == 'ignore':
                    self.counts[zone.name] += 1
            return self._finish(person, 'ignored')

        records = []
        names = [zone.name for zone in matched]
        for name in list(person.visits):
            if name not in names:
                records.append(self._record(person, person.visits.pop(name),
                                            'ZONE_EXIT', 'CLOSED', t, 'left_zone'))
        for name in names:
            self.counts[name] += 1
            if name not in person.visits:
                visit = Episode(t, 1., {'zone': name, 'anchor': 'box_bottom_center'})
                person.visits[name] = visit
                records.append(self._record(person, visit, 'ZONE_ENTRY', 'OPEN', t))
        self.dwell[person.tracking_id] = {k: t - v.start for k, v in person.visits.items()}

        monitored = not self.monitors or bool(self.monitors.intersection(names))
        signals = analysis.signals if monitored else {}
        for kind in list(person.alerts):
            if kind not in signals:
                reason = 'outside_monitor' if not monitored else (
                    'insufficient_data' if analysis.state == 'UNKNOWN' else 'signal_ended')
                records.append(self._record(person, person.alerts.pop(kind), kind, 'CLOSED', t, reason))
                person.cooldown_until[kind] = t + self.cooldown
        for kind, score in signals.items():
            features = dict(analysis.features, posture=analysis.posture, state=analysis.state,
                            gesture=analysis.gesture, zones=names)
            episode = person.alerts.get(kind)
            if episode:
                escalated = (analysis.state == 'ALERT_CANDIDATE'
                             and episode.features['state'] != analysis.state)
                episode.score, episode.features = score, features
                if escalated:
                    records.append(self._record(person, episode, kind, 'UPDATED', t))
            elif t >= person.cooldown_until.get(kind, t):
                episode = person.alerts[kind] = Episode(t, score, features)
                records.append(self._record(person, episode, kind, 'OPEN', t))
        return records

    def update(self, t, session, poses, analyses, width, height) -> list[dict]:
        if not isfinite(t) or width <= 0 or height <= 0:
            raise ValueError('Invalid event time or frame dimensions.')
        records = []
        self.counts = dict.fromkeys(self.counts, 0)
        self.dwell.clear()
        for tid, person in list(self.people.items()):
            if session != self.session:
                reason = 'session_changed'
            elif t < person.last:
                reason = 'time_reset'
            elif t - person.last >= self.expiry_s:
                reason = 'expired'
            elif tid in analyses and person.generation != analyses[tid].generation:
                reason = 'track_reused'
            else:
                continue
            records.extend(self._finish(self.people.pop(tid), reason))
        self.session = session
        seen = set()
        for pose in poses:
            tid = pose.track_id
            if tid is None or tid in seen or tid not in analyses:
                continue
            seen.add(tid)
            analysis = analyses[tid]
            if tid not in self.people:
                self.people[tid] = Person(tid, analysis.generation, t)
            person = self.people[tid]
            x1, _, x2, y2 = pose.box
            point = ((x1 + x2) / (2 * width), y2 / height)
            records.extend(self._observe(t, person, analysis, point))
            person.last = t
        return records

    def close(self, t) -> list[dict]:
        try:
            return [record for person in self.people.values()
                    for record in self._finish(person, 'stream_ended')]
        finally:
            self.people.clear()
            self.dwell.clear()
            self.counts = dict.fromkeys(self.counts, 0)
            if self._log:
                self._log.close()
                self._log = None


DECISIONS = ('CONFIRMED', 'DISMISSED', 'INCONCLUSIVE')


def review(source: Path, event_id: UUID, decision: str, output: Path):
    """Write a separate review record. The original observations remain immutable."""
    if decision not in DECISIONS:
        raise ConfigurationError('Invalid review status.')
    with _local_jsonl(source, 'r') as stream:
        for line in stream:
            row = json.loads(line)
            if (isinstance(row, dict) and row.get('event_id') == str(event_id)
                    and row.get('human_review_status') == 'PENDING'):
                break
        else:
            raise ConfigurationError('Reviewable event not found.')
    with _local_jsonl(output, 'x') as stream:
        record = dict(event_id=str(event_id), human_review_status=decision,
                      reviewed_at=datetime.now(timezone.utc).isoformat())
        stream.write(json.dumps(record) + '\n')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Record an offline human review of an event.')
    parser.add_argument('source', type=Path)
    parser.add_argument('event_id', type=UUID)
    parser.add_argument('decision', choices=DECISIONS)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        review(args.source, args.event_id, args.decision, args.output)
    except (OSError, ValueError, RecursionError):
        parser.error('Check event log, event ID and new local .jsonl output path.')
