"""Interchangeable reference fusion algorithms and isolated incident state."""
from dataclasses import dataclass, field, replace
from math import exp, prod
from time import perf_counter
from typing import Protocol

from .evidence import MODALITIES, EvidenceBundle, FusionConfig, FusionResult, number


class FusionAlgorithm(Protocol):
    def update(self, evidence: EvidenceBundle) -> FusionResult: ...
    def reset(self) -> None: ...


@dataclass
class Incident:
    time: float | None = None
    score: float | None = None
    level: int = 0
    candidate: int = 0
    candidate_at: float = 0.
    last_alert: float = float('-inf')
    alert_level: int = 0
    seen: dict = field(default_factory=dict)
    override_times: dict = field(default_factory=dict)


STATES = ('LOW_INDICATION', 'OBSERVATION', 'REVIEW_REQUIRED', 'URGENT_REVIEW')


class Engine:
    def __init__(self, name, config=None, model=None, validators=None):
        self.name = name
        self.config = config or FusionConfig()
        self.incidents = {}
        self.model = model
        self.validators = dict(validators or {})

    def source_validated(self, evidence):
        """Real sources need a registered source/modality validator.

        The synthetic attestation path is restricted to explicit lab metadata.
        Adapter exceptions fail closed and never trigger expedited review.
        """
        validator = self.validators.get((evidence.source_id, evidence.modality))
        if validator is not None:
            try:
                return validator(evidence) is True
            except Exception:
                return False
        return (evidence.source == 'synthetic' and evidence.model_version.startswith('synthetic')
                and evidence.validated is True)

    def reset(self):
        self.incidents.clear()

    def release(self, incident_id):
        """Explicit retention boundary, controlled by incident owner."""
        self.incidents.pop(incident_id, None)

    def update(self, bundle):
        start = perf_counter()
        c = self.config
        if (not isinstance(bundle.incident_id, str) or not bundle.incident_id
                or not number(bundle.timestamp) or bundle.timestamp < 0):
            raise ValueError('Incident ID and finite timestamp required')
        r = FusionResult(self.name, bundle.incident_id, bundle.timestamp)
        state = self.incidents.setdefault(bundle.incident_id, Incident())
        def finish():
            r.processing_latency_ms = (perf_counter() - start) * 1000
            return r
        if state.time is not None and bundle.timestamp <= state.time:
            r.explanation.append('Duplicate or out-of-order bundle; state unchanged')
            return finish()
        if state.time is not None and bundle.timestamp - state.time > c.reset_after:
            state = self.incidents[bundle.incident_id] = Incident()
            r.explanation.append('Stale incident accumulation reset')
        valid = {}
        rejected = {m: 'missing' for m in MODALITIES}
        # An ambiguous same-modality bundle is rejected rather than silently double counted.
        counts = {m: sum(e.modality == m for e in bundle.evidence) for m in MODALITIES}
        for e in bundle.evidence:
            m = e.modality
            if m not in MODALITIES:
                r.explanation.append('Unknown modality rejected')
                continue
            r.raw_scores[m] = e.score if number(e.score) and 0 <= e.score <= 1 else None
            why = None
            if counts[m] > 1:
                why = 'ambiguous duplicate modality'
            elif not number(e.timestamp) or e.timestamp < 0 or not number(e.quality) or not 0 <= e.quality <= 1:
                why = 'invalid timestamp or quality'
            elif type(e.available) is not bool or not e.available:
                why = 'unavailable'
            elif e.score is None:
                why = 'missing'
            elif not number(e.score) or not 0 <= e.score <= 1:
                why = 'invalid score'
            elif any(not isinstance(v, str) or not v for v in (e.source_id, e.model_version, e.source)):
                why = 'missing provenance'
            elif any(v is not None and (not isinstance(v, str) or not v)
                     for v in (e.location, e.event_id, e.observation_id)):
                why = 'invalid association metadata'
            elif e.timestamp > bundle.timestamp:
                why = 'future timestamp'
            elif bundle.timestamp - e.timestamp >= c.max_age:
                why = 'expired'
            elif c.association and ((e.event_id is not None and e.event_id != bundle.incident_id)
                  or (e.location is not None and bundle.location is not None and e.location != bundle.location)):
                why = 'unrelated incident or location'
            elif c.association and bundle.timestamp - e.timestamp > c.association_window:
                why = 'outside association window'
            elif c.association and (e.location is None or bundle.location is None) and e.event_id != bundle.incident_id:
                why = 'uncertain localization; explicit event association required'
            key = (m, e.source_id if isinstance(e.source_id, str) else '')
            previous = state.seen.get(key)
            if why is None and previous and (e.timestamp <= previous[0] or
                      (e.observation_id is not None and e.observation_id == previous[1])):
                why = 'duplicate or out-of-order observation'
            q = e.quality * max(0., 1 - (bundle.timestamp - e.timestamp) / c.max_age) if why is None else 0.
            if why is None and (q <= 0 or q < c.min_reliability):
                why = 'low quality'
            if why:
                rejected[m] = why
                continue
            valid[m] = (e, q)
            state.seen[key] = (e.timestamp, e.observation_id)
            r.association_uncertain |= e.location is None or bundle.location is None
        if r.association_uncertain:
            r.explanation.append('Spatial association uncertain; explicit incident association does not identify a sound source')
        selected = ('V', 'T') if self.name == 'M0' else ('A', 'K') if self.name == 'M1' else MODALITIES
        valid = {m: v for m, v in valid.items() if m in selected}
        r.missing_evidence = {m: rejected[m] for m in selected if m not in valid}
        r.reliability_scores = {m: v[1] for m, v in valid.items()}
        weights = dict(zip(MODALITIES, c.weights))
        coverage = sum(weights[m] * q for m, (_, q) in valid.items())
        r.evidence_coverage = coverage
        if not valid or coverage == 0:
            r.explanation.append('No usable evidence; absence is not evidence of safety')
            r.explanation.extend(f'{m}: {reason}' for m, reason in r.missing_evidence.items())
            state.candidate = state.level
            state.candidate_at = bundle.timestamp
            return finish()
        adaptive = self.name in ('M5', 'M7') and c.adaptive
        effective = {m: weights[m] * (q if adaptive else 1) for m, (_, q) in valid.items()}
        if self.name in ('M2',) or (self.name == 'M7' and not c.adaptive):
            # Fixed full denominator: missing contributions unobserved, score is a lower evidence sum.
            divisor = 1.
        else:
            divisor = sum(effective.values())
        r.effective_weights = {m: w / divisor if divisor else 0 for m, w in effective.items()}
        if self.name == 'M6':
            score = self.model.predict({m: e.score for m, (e, _) in valid.items()}, r.reliability_scores)
            r.effective_weights = {}
        elif self.name == 'M3':
            score = max(e.score for e, _ in valid.values())
            r.effective_weights = {}
        elif self.name == 'M4':
            score = 1 - prod(1 - e.score for e, _ in valid.values())
            r.effective_weights = {}
        else:
            score = sum(r.effective_weights[m] * e.score for m, (e, _) in valid.items())
            if self.name == 'M7' and c.hierarchical:
                # Cap each correlated group's confidence mass at its strongest member.
                groups = []
                for group in (('V', 'T'), ('A', 'K')):
                    members = [m for m in group if m in valid]
                    mass = sum(effective[m] for m in members)
                    if mass:
                        group_score = sum(effective[m] * valid[m][0].score for m in members) / mass
                        group_quality = max(valid[m][1] for m in members)
                        groups.append((members, group_score, .5 * group_quality, mass))
                denom = sum(g[2] for g in groups)
                score = sum(g[1] * g[2] for g in groups) / denom
                r.effective_weights = {m: effective[m] / mass * group_mass / denom
                                       for members, _, group_mass, mass in groups for m in members}
                r.explanation.append('Hierarchical equal-prior groups with max within-group reliability')
        r.instantaneous_score = score
        temporal = self.name == 'M7' and c.temporal
        if temporal and state.score is not None and state.time is not None:
            alpha = 1 - exp(-(bundle.timestamp - state.time) / c.tau)
            score = alpha * score + (1 - alpha) * state.score
        r.temporal_score = score
        machine = self.name == 'M7' and c.state_machine
        level = sum(score >= threshold for threshold in c.thresholds)
        override = False
        if self.name == 'M7' and c.override:
            for m, (e, q) in valid.items():
                if (e.score >= c.override_threshold and q >= c.override_reliability and self.source_validated(e)
                        and bundle.timestamp - e.timestamp <= c.association_window
                        and not r.association_uncertain
                        and bundle.timestamp - state.override_times.get(m, float('-inf')) >= c.cooldown):
                    override = True
                    state.override_times[m] = bundle.timestamp
            if override:
                level = 3
                r.explanation.append('Source-validated strong evidence requests expedited human review')
        if coverage < c.min_coverage and not override:
            r.explanation.append('Insufficient evidence coverage; normalized score can amplify a lone indicator')
            state.time, state.score = bundle.timestamp, score
            state.candidate = state.level = 0
            r.decision = 'UNKNOWN'
            return finish()
        if machine and not override:
            if level < state.level and score >= c.thresholds[state.level - 1] - c.hysteresis:
                level = state.level
            if level != state.candidate:
                state.candidate, state.candidate_at = level, bundle.timestamp
            if level != state.level and bundle.timestamp - state.candidate_at < c.persistence:
                level = state.level
        previous_level = state.level
        r.decision = STATES[level]
        if machine and previous_level >= 2 and level == 0:
            r.decision = 'RESOLVED'
        r.override_triggered = override
        r.human_verification_required = level >= 2
        r.alert_emitted = level >= 2 and (level > state.alert_level or bundle.timestamp - state.last_alert >= c.cooldown)
        if r.alert_emitted:
            state.last_alert, state.alert_level = bundle.timestamp, level
        state.time, state.score, state.level = bundle.timestamp, score, level
        r.explanation.append('Experimental indication only; human verification required for review states')
        r.explanation.extend(f'{m}: {reason}' for m, reason in r.missing_evidence.items())
        return finish()


def make_algorithm(name, config=None, model=None, validators=None):
    name = name.upper()
    c = config or FusionConfig()
    if name.startswith('A') and len(name) == 2 and name[1].isdigit() and int(name[1]) <= 6:
        stage = int(name[1])
        engine = Engine('M7', replace(c, adaptive=stage >= 1, temporal=stage >= 2,
                       override=stage >= 3, state_machine=stage >= 4,
                       hierarchical=stage >= 5, association=stage >= 6), validators=validators)
        original = engine.update
        def update(bundle):
            result = original(bundle)
            result.algorithm = name
            return result
        engine.update = update
        return engine
    if name == 'M6':
        if model is None:
            raise ValueError('M6 requires a separately trained logistic model; see logistic module')
        return Engine(name, c, model, validators)
    if name not in ('M0', 'M1', 'M2', 'M3', 'M4', 'M5', 'M7'):
        raise ValueError('Unknown fusion algorithm')
    return Engine(name, c, validators=validators)
