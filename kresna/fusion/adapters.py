"""Interfaces only: detector confidence is never mapped to emergency evidence."""
from typing import Protocol
from math import prod
from .evidence import Evidence, EvidenceBundle
from .evidence import number


class EvidenceAdapter(Protocol):
    def evidence(self, observation: object) -> EvidenceBundle:
        """Supply behavioral indications with measured quality and provenance."""
        ...


class ReliabilityAdapter(Protocol):
    def quality(self, observation: object) -> float:
        """Return measured [0,1] quality; absent measurements must stay absent."""
        ...


class MeasuredQuality:
    """Configurable product of measured normalized factors, never guessed values.

    Input factors must already be normalized by a sensor-specific calibration.
    Missing configured factors returns None so callers mark evidence missing.
    Products penalize multiple degradations; they are a heuristic, not calibration.
    """
    def __init__(self, factors):
        self.factors = tuple(factors)
        if not self.factors or len(set(self.factors)) != len(self.factors):
            raise ValueError('Distinct measured quality factors required')

    def quality(self, observation):
        values = [observation.get(name) for name in self.factors]
        if any(v is None for v in values):
            return None
        if any(not number(v) or not 0 <= v <= 1 for v in values):
            raise ValueError('Quality measurements must be normalized to [0,1]')
        return prod(values)
