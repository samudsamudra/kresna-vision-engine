"""Coordinate analysis only after the frame passes freshness checks."""
from collections import deque
import json
from time import monotonic

from .config import ConfigurationError


class Pipeline:
    def __init__(self, args, config):
        from .behavior import Behavior
        self.args = args
        self.recent = deque(maxlen=4)
        self.analysis = {}
        self.events = self.output = self.behavior = None
        self.last_t = 0.
        try:
            settings = json.loads(args.thresholds.read_text(encoding='utf-8-sig')) if args.thresholds else {}
            if not isinstance(settings, dict) or any(type(x) not in (int, float) for x in settings.values()):
                raise ValueError
            self.confidence = settings.get('min_conf', .5)
            if args.mode == 'behavior':
                from .events import Events
                self.behavior = Behavior(**settings)
                self.events = Events(config.camera_id, args.zones, args.event_log, args.cooldown,
                                     expiry_s=settings.get('expiry_s', 2.))
                if args.frames:
                    self.output = args.frames.open('x', encoding='utf8')
            else:
                Behavior(**settings)  # validate shared pose confidence setting
        except (ValueError, TypeError, OSError) as exc:
            raise ConfigurationError('Check thresholds, zones and writable output paths. Use new filenames.') from exc

    def emit(self, records):
        for record in records:
            self.recent.append(record)
            if self.args.events_stdout:
                print(json.dumps(record, allow_nan=False), flush=True)

    def update(self, packet, outcome, start):
        if not self.behavior:
            return
        self.last_t = t = packet.media_s if packet.media_s is not None else packet.received_at - start
        session = outcome.tracker_session
        poses = outcome.poses
        self.analysis = self.behavior.update(t, session, poses)
        h, w = packet.image.shape[:2]
        self.emit(self.events.update(t, session, poses, self.analysis, w, h))
        if self.output:
            people = []
            for pose in poses:
                item = self.analysis.get(pose.track_id)
                if item is None:
                    continue
                x, y, x2, y2 = pose.box
                people.append(dict(id=f'{session}-{item.generation}-{pose.track_id}',
                                   aspect=(x2-x)/max(y2-y, 1), posture=item.posture,
                                   state=item.state, signals=item.signals))
            row = dict(time=t, ready_time=max(t, monotonic() - start), people=people)
            self.output.write(json.dumps(row, allow_nan=False) + '\n')

    def close(self):
        if self.output:
            self.output.close()
        if self.events:
            self.emit(self.events.close(self.last_t))
