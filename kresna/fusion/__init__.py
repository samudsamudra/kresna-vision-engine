"""Opt-in CPU-only experimental decision fusion; no live sensors are activated."""
from .evidence import Evidence, EvidenceBundle, FusionConfig, FusionResult
from .engine import FusionAlgorithm, make_algorithm

__all__ = ['Evidence', 'EvidenceBundle', 'FusionConfig', 'FusionResult',
           'FusionAlgorithm', 'make_algorithm']
