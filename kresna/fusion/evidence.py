"""Explicit evidence and uncertainty representation for laboratory and adapters."""
from dataclasses import asdict, dataclass, field
from math import isfinite

MODALITIES = ('V', 'T', 'A', 'K')


def number(value):
    return type(value) in (int, float) and isfinite(value)


@dataclass(frozen=True)
class Evidence:
    modality: str
    score: float | None
    timestamp: float
    source_id: str
    location: str | None = 'lab'
    event_id: str | None = None
    quality: float = 1.
    available: bool = True
    model_version: str = 'synthetic'
    source: str = 'synthetic'
    validated: bool = False
    observation_id: str | None = None


@dataclass(frozen=True)
class EvidenceBundle:
    incident_id: str
    timestamp: float
    evidence: tuple[Evidence, ...]
    location: str | None = 'lab'


@dataclass(frozen=True)
class FusionConfig:
    weights: tuple[float, ...] = (.35, .20, .20, .25)
    thresholds: tuple[float, ...] = (.4, .6, .8)
    tau: float = 1.
    persistence: float = .5
    hysteresis: float = .05
    cooldown: float = 10.
    min_coverage: float = .25
    min_reliability: float = .05
    override_threshold: float = .95
    override_reliability: float = .8
    association_window: float = 1.
    max_age: float = 2.
    reset_after: float = 5.
    hierarchical: bool = False
    association: bool = True
    temporal: bool = True
    override: bool = True
    state_machine: bool = True
    adaptive: bool = True

    def __post_init__(self):
        if (len(self.weights) != 4 or any(not number(w) or w < 0 for w in self.weights)
                or abs(sum(self.weights) - 1) > 1e-9):
            raise ValueError('Four nonnegative weights must sum to one')
        if (len(self.thresholds) != 3 or any(not number(x) or not 0 < x < 1 for x in self.thresholds)
                or not self.thresholds[0] < self.thresholds[1] < self.thresholds[2]):
            raise ValueError('Thresholds must be strictly increasing in (0,1)')
        for name in ('tau', 'max_age', 'reset_after', 'association_window'):
            if not number(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive and finite')
        for name in ('persistence', 'cooldown', 'hysteresis', 'min_coverage', 'min_reliability',
                     'override_threshold', 'override_reliability'):
            v = getattr(self, name)
            if not number(v) or v < 0 or (name not in ('persistence', 'cooldown') and v > 1):
                raise ValueError(f'Invalid {name}')
        for name in ('hierarchical', 'association', 'temporal', 'override', 'state_machine', 'adaptive'):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f'{name} must be boolean')


@dataclass
class FusionResult:
    algorithm: str
    incident_id: str
    timestamp: float
    version: str = '0.1.0-experimental'
    raw_scores: dict = field(default_factory=dict)
    effective_weights: dict = field(default_factory=dict)
    reliability_scores: dict = field(default_factory=dict)
    evidence_coverage: float = 0.
    instantaneous_score: float | None = None
    temporal_score: float | None = None
    decision: str = 'UNKNOWN'
    override_triggered: bool = False
    alert_emitted: bool = False
    human_verification_required: bool = False
    association_uncertain: bool = False
    missing_evidence: dict = field(default_factory=dict)
    explanation: list = field(default_factory=list)
    processing_latency_ms: float = 0.

    def to_dict(self):
        return asdict(self)
