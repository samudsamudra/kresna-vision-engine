"""Deterministic synthetic indications, never production detector confidences."""
from dataclasses import dataclass
import random

from kresna.fusion import Evidence, EvidenceBundle


NAMES = (
    'Normal urban activity', 'Temporary visual false positive',
    'Static background misclassified as a person', 'Ordinary hand waving',
    'Exercise or harmless physical interaction', 'Sustained visual distress',
    'Strong acoustic distress', 'Emergency keyword in a blind spot',
    'Visual emergency without acoustic evidence', 'Correlated visual and temporal',
    'Correlated acoustic and keyword', 'Camera unavailable', 'Microphone unavailable',
    'All sensors unavailable', 'Poor illumination', 'High background noise',
    'Detection flickering', 'Variable frame rate', 'Stale or delayed evidence',
    'Out-of-order observations', 'Multiple independent incidents',
    'Unrelated visual and acoustic observations', 'Sudden strong emergency evidence',
    'Recovery after an emergency indication', 'Sensor reconnection',
)


@dataclass(frozen=True)
class Event:
    incident_id: str
    start: float
    end: float


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    name: str
    bundles: tuple[EvidenceBundle, ...]
    events: tuple[Event, ...]
    duration: float = 12.0
    synthetic: bool = True


def generate(seed=2026):
    """One independent 12-second recording per scenario; events span [3, 8]."""
    rng = random.Random(seed)
    output = []
    positives = {6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 18, 21, 23, 24, 25}
    for number, name in enumerate(NAMES, 1):
        sid = f'S{number:02d}'
        bundles, events = [], []
        incident_ids = [sid + '-incident']
        if number == 21:
            incident_ids.append(sid + '-independent')
        if number in positives:
            events = [Event(incident, 3.0, 8.0) for incident in incident_ids]
        times = [i * .25 for i in range(49)]
        if number == 18:
            times = [0.0]
            while times[-1] < 12:
                times.append(min(12.0, times[-1] + rng.choice([.1, .2, .5, .7])))
        for index, t in enumerate(times):
            for incident in incident_ids:
                active = 3 <= t <= 8
                scores = [.08 + rng.random() * .08 for _ in range(4)]
                quality, available = [1.] * 4, [True] * 4
                if number in positives and active:
                    scores = [.88, .86, .88, .90]
                if number in (6, 9, 10, 13) and active:
                    scores = [.95, .90, .05, .05]
                if number in (7, 11, 12) and active:
                    scores = [.05, .05, .97, .94]
                if number == 8 and active:
                    scores = [.03, .03, .05, .99]
                if number == 2 and 4 <= t < 4.5:
                    scores[0] = .99
                if number == 3 and 3 <= t <= 8:
                    scores[0], quality[0] = .94, .25
                if number == 4 and 3 <= t <= 8:
                    scores[:2] = [.65, .35]
                if number == 5 and 3 <= t <= 8:
                    scores[:2] = [.80, .75]
                if number in (8, 12):
                    available[:2] = [False, False]
                if number in (9, 13):
                    available[2:] = [False, False]
                if number == 14 or (number == 25 and 2 <= t < 5):
                    available = [False] * 4
                if number == 15:
                    quality[:2] = [.1, .15]
                if number == 16:
                    quality[2:] = [.1, .1]
                if number == 17 and 3 <= t <= 8:
                    scores[:2] = [.95, .9] if index % 2 else [.05, .05]
                if number == 22 and 3 <= t <= 8:
                    scores = [.75, .75, .9, .9]
                if number == 23 and active:
                    scores = [.99] * 4
                evidence = []
                for j, modality in enumerate('VTAK'):
                    stamp = t - 5 if number == 19 else t
                    if number == 20 and index % 3 == 0:
                        stamp = max(0, t - 1)
                    location = 'remote' if number == 22 and j >= 2 else 'lab'
                    # Unknown direction is an explicit association uncertainty.
                    if number == 8 and j >= 2:
                        location = None
                    evidence.append(Evidence(
                        modality=modality, score=scores[j], timestamp=stamp,
                        source_id=f'{incident}-' + ('camera' if j < 2 else 'microphone'),
                        location=location, event_id=incident, quality=quality[j],
                        available=available[j], model_version='synthetic-v1',
                        source='synthetic', validated=number in (7, 8, 23),
                        observation_id=f'{incident}-{modality}-{index}',
                    ))
                bundles.append(EvidenceBundle(incident_id=incident, timestamp=t,
                                              evidence=tuple(evidence), location='lab'))
        output.append(Scenario(sid, name, tuple(bundles), tuple(events)))
    return output
