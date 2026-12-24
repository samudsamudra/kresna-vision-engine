"""Deterministic mathematical and safety invariants; no devices or model weights."""
from dataclasses import replace
from math import exp, nan, inf

import pytest

from kresna.fusion import Evidence, EvidenceBundle, FusionConfig, make_algorithm


def bundle(t=0., scores=(.2, .4, .6, .8), incident='case', **metadata):
    evidence = tuple(Evidence(modality=m, score=x, timestamp=t, source_id=f'sensor-{m}',
                              observation_id=f'{incident}-{m}-{t}', **metadata)
                     for m, x in zip('VTAK', scores))
    return EvidenceBundle(incident, t, evidence)


@pytest.mark.parametrize('name,expected', [
    ('M0', (.35*.2 + .2*.4)/.55),
    ('M1', (.2*.6 + .25*.8)/.45),
    ('M2', .35*.2 + .2*.4 + .2*.6 + .25*.8),
    ('M3', .8), ('M4', 1-.8*.6*.4*.2),
    ('M5', .35*.2 + .2*.4 + .2*.6 + .25*.8),
])
def test_baseline_formulas(name, expected):
    result = make_algorithm(name).update(bundle())
    assert result.instantaneous_score == pytest.approx(expected)


def test_adaptive_reliability_formula():
    rows = list(bundle(scores=(1., 0., 0., 0.)).evidence)
    rows[0] = replace(rows[0], quality=.5)
    result = make_algorithm('M5').update(EvidenceBundle('case', 0., tuple(rows)))
    assert result.evidence_coverage == pytest.approx(.825)
    assert result.instantaneous_score == pytest.approx(.175/.825)


def test_observed_zero_is_available_evidence():
    result = make_algorithm('M7').update(bundle(scores=(0.,)*4))
    assert result.instantaneous_score == 0
    assert result.evidence_coverage == pytest.approx(1)
    assert result.decision != 'UNKNOWN'


@pytest.mark.parametrize('metadata', [{'available': False}, {'quality': 0.}])
def test_zero_denominator_unknown(metadata):
    result = make_algorithm('M7').update(bundle(**metadata))
    assert result.instantaneous_score is None
    assert result.decision == 'UNKNOWN'
    assert result.evidence_coverage == 0


def test_no_observations_unknown():
    result = make_algorithm('M7').update(EvidenceBundle('case', 0., ()))
    assert result.decision == 'UNKNOWN'
    assert result.instantaneous_score is None


def test_expired_evidence_excluded():
    old = bundle()
    result = make_algorithm('M3').update(replace(old, timestamp=10.))
    assert result.instantaneous_score is None
    assert result.decision == 'UNKNOWN'


@pytest.mark.parametrize('score', [nan, inf, -inf, -.01, 1.01, 'high', True])
def test_invalid_score_marked_and_excluded(score):
    result = make_algorithm('M7').update(bundle(scores=(score,)*4))
    assert result.decision == 'UNKNOWN'
    assert result.instantaneous_score is None
    assert result.evidence_coverage == 0


@pytest.mark.parametrize('changes', [{'quality': nan}, {'quality': 1.1}, {'timestamp': inf},
                                     {'timestamp': -1.}, {'source_id': ''}])
def test_invalid_metadata_marked_and_excluded(changes):
    packet = bundle()
    packet = replace(packet, evidence=tuple(replace(e, **changes) for e in packet.evidence))
    result = make_algorithm('M7').update(packet)
    assert result.decision == 'UNKNOWN'
    assert result.evidence_coverage == 0


def test_future_observations_rejected():
    packet = replace(bundle(10.), timestamp=0.)
    assert make_algorithm('M7').update(packet).decision == 'UNKNOWN'


def test_missing_is_distinct_from_observed_zero():
    result = make_algorithm('M5').update(bundle(scores=(0., None, None, None)))
    assert result.instantaneous_score == 0.
    assert result.evidence_coverage == pytest.approx(.35)
    assert 'V' not in result.missing_evidence
    assert set(result.missing_evidence) == {'T', 'A', 'K'}


def test_time_aware_ema():
    algorithm = make_algorithm('M7', FusionConfig(tau=2., override=False))
    assert algorithm.update(bundle(scores=(0.,)*4)).temporal_score == 0
    result = algorithm.update(bundle(1., (1.,)*4))
    assert result.temporal_score == pytest.approx(1-exp(-.5))
    result = algorithm.update(bundle(3., (1.,)*4))
    assert result.temporal_score == pytest.approx(1-exp(-1.5))


def test_missing_does_not_accumulate_zero_and_long_gap_resets():
    algorithm = make_algorithm('M7', FusionConfig(override=False, reset_after=5.))
    algorithm.update(bundle(scores=(.9,)*4))
    result = algorithm.update(EvidenceBundle('case', 1., ()))
    assert result.decision == 'UNKNOWN'
    assert result.temporal_score in (None, .9)
    assert algorithm.update(bundle(10., (.2,)*4)).temporal_score == pytest.approx(.2)


def test_duplicate_and_out_of_order_never_accumulate_again():
    algorithm = make_algorithm('M7', FusionConfig(override=False))
    algorithm.update(bundle(scores=(0.,)*4))
    high = bundle(1., (.9,)*4)
    previous = algorithm.update(high).temporal_score
    for packet in [high, bundle(.5, (1.,)*4), high]:
        result = algorithm.update(packet)
        assert result.temporal_score is None or result.temporal_score <= previous + 1e-12
        assert not result.alert_emitted


def test_independent_incident_state():
    algorithm = make_algorithm('M7', FusionConfig(override=False))
    algorithm.update(bundle(scores=(1.,)*4, incident='one'))
    result = algorithm.update(bundle(scores=(0.,)*4, incident='two'))
    assert result.temporal_score == 0.
    assert result.incident_id == 'two'


def test_reset_discards_history():
    algorithm = make_algorithm('M7', FusionConfig(override=False))
    algorithm.update(bundle(scores=(1.,)*4))
    algorithm.reset()
    assert algorithm.update(bundle(scores=(0.,)*4)).temporal_score == 0.


def test_override_requires_source_validation():
    config = FusionConfig(override_threshold=.95, persistence=10.)
    unvalidated = make_algorithm('M7', config).update(bundle(scores=(1.,)*4))
    validated = make_algorithm('M7', config).update(bundle(scores=(1.,)*4, validated=True))
    assert not unvalidated.override_triggered
    assert validated.override_triggered
    assert validated.decision == 'URGENT_REVIEW'
    assert validated.to_dict()['human_verification_required']


def test_override_rejects_low_quality_and_stale():
    config = FusionConfig(override_reliability=.8)
    assert not make_algorithm('M7', config).update(bundle(scores=(1.,)*4,
                                                        validated=True, quality=.5)).override_triggered
    stale = replace(bundle(scores=(1.,)*4, validated=True), timestamp=10.)
    assert not make_algorithm('M7', config).update(stale).override_triggered


def test_real_source_cannot_self_attest_override():
    packet = bundle(scores=(1.,)*4, validated=True,
                    source='behavior-adapter', model_version='pose-behavior-1')
    result = make_algorithm('M7', FusionConfig(persistence=10.)).update(packet)
    assert not result.override_triggered
    assert not result.alert_emitted


def test_registered_source_specific_validator_allows_override():
    packet = bundle(scores=(1.,)*4, source='behavior-adapter', model_version='pose-behavior-1')
    calls = []
    def validate(evidence):
        calls.append(evidence)
        return evidence.source == 'behavior-adapter' and evidence.model_version == 'pose-behavior-1'
    result = make_algorithm('M7', FusionConfig(persistence=10.),
                            validators={('sensor-V', 'V'): validate}).update(packet)
    assert result.override_triggered
    assert result.alert_emitted
    assert len(calls) == 1
    assert calls[0].modality == 'V'


@pytest.mark.parametrize('answer', [False, None, 1, 'yes'])
def test_registered_validator_requires_exact_true(answer):
    packet = bundle(scores=(1.,)*4, validated=True,
                    source='behavior-adapter', model_version='pose-behavior-1')
    validators = {(f'sensor-{m}', m): lambda evidence: answer for m in 'VTAK'}
    assert not make_algorithm('M7', validators=validators).update(packet).override_triggered


def test_registered_validator_exceptions_fail_closed():
    packet = bundle(scores=(1.,)*4, validated=True,
                    source='behavior-adapter', model_version='pose-behavior-1')
    def broken(evidence):
        raise RuntimeError('Unavailable validator')
    validators = {(f'sensor-{m}', m): broken for m in 'VTAK'}
    assert not make_algorithm('M7', validators=validators).update(packet).override_triggered


def test_registered_validator_does_not_apply_to_other_source():
    packet = bundle(scores=(1.,)*4, validated=True,
                    source='behavior-adapter', model_version='pose-behavior-1')
    validators = {('unrelated-sensor', m): lambda evidence: True for m in 'VTAK'}
    assert not make_algorithm('M7', validators=validators).update(packet).override_triggered


def test_override_dedup_and_new_incident():
    algorithm = make_algorithm('M7', FusionConfig(cooldown=10.))
    first = algorithm.update(bundle(scores=(1.,)*4, validated=True))
    repeated = algorithm.update(bundle(.1, (1.,)*4, validated=True))
    independent = algorithm.update(bundle(.1, (1.,)*4, incident='new', validated=True))
    assert first.alert_emitted
    assert not repeated.alert_emitted
    assert independent.alert_emitted


def test_spatial_mismatch_excluded():
    packet = bundle(scores=(1.,)*4, location='elsewhere')
    result = make_algorithm('M7').update(packet)
    assert result.decision == 'UNKNOWN'
    assert result.evidence_coverage == 0.


def test_event_correlation_mismatch_excluded():
    result = make_algorithm('M7').update(bundle(event_id='different'))
    assert result.decision == 'UNKNOWN'


def test_unknown_direction_explained():
    result = make_algorithm('M7').update(bundle(location=None))
    assert any('uncertain' in str(item).lower() for item in result.explanation)


def test_persistence_hysteresis_and_recovery():
    algorithm = make_algorithm('M7', FusionConfig(temporal=False, override=False,
                                                persistence=.5, hysteresis=.05))
    assert algorithm.update(bundle(scores=(.7,)*4)).decision == 'LOW_INDICATION'
    assert algorithm.update(bundle(.4, (.7,)*4)).decision == 'LOW_INDICATION'
    assert algorithm.update(bundle(.5, (.7,)*4)).decision == 'REVIEW_REQUIRED'
    assert algorithm.update(bundle(.6, (.58,)*4)).decision == 'REVIEW_REQUIRED'
    assert algorithm.update(bundle(1., (.1,)*4)).decision == 'REVIEW_REQUIRED'
    assert algorithm.update(bundle(1.5, (.1,)*4)).decision == 'RESOLVED'
    assert algorithm.update(bundle(1.6, (.1,)*4)).decision == 'LOW_INDICATION'


def test_escalation_bypasses_cooldown():
    algorithm = make_algorithm('M7', FusionConfig(temporal=False, override=False,
                                                persistence=0., cooldown=10.))
    assert algorithm.update(bundle(scores=(.7,)*4)).alert_emitted
    higher = algorithm.update(bundle(.1, (.9,)*4))
    assert higher.decision == 'URGENT_REVIEW'
    assert higher.alert_emitted
    assert not algorithm.update(bundle(.2, (.9,)*4)).alert_emitted


def test_transient_recovery_cannot_retrigger_same_incident_during_cooldown():
    algorithm = make_algorithm('M7', FusionConfig(temporal=False, override=False,
                                                persistence=0., cooldown=10.))
    assert algorithm.update(bundle(scores=(.7,)*4)).alert_emitted
    assert algorithm.update(bundle(.1, (.1,)*4)).decision == 'RESOLVED'
    same_incident = algorithm.update(bundle(.2, (.7,)*4))
    assert same_incident.decision == 'REVIEW_REQUIRED'
    assert not same_incident.alert_emitted
    assert algorithm.update(bundle(.2, (.7,)*4, incident='independent')).alert_emitted
    assert algorithm.update(bundle(10.1, (.7,)*4)).alert_emitted


def test_hierarchical_group_formula_and_effective_weights():
    config = FusionConfig(temporal=False, override=False, hierarchical=True)
    result = make_algorithm('M7', config).update(bundle())
    visual = (.35*.2 + .2*.4)/.55
    acoustic = (.2*.6 + .25*.8)/.45
    assert result.instantaneous_score == pytest.approx((visual+acoustic)/2)
    assert sum(result.effective_weights.values()) == pytest.approx(1.)
    assert result.effective_weights['V'] == pytest.approx(.5*.35/.55)


def test_low_coverage_exposed_without_false_certainty():
    result = make_algorithm('M7').update(bundle(scores=(None, None, 1., None)))
    assert result.instantaneous_score == 1.
    assert result.evidence_coverage == pytest.approx(.2)
    assert result.decision == 'UNKNOWN'
    assert not result.alert_emitted


def test_same_modality_duplicates_excluded():
    packet = bundle(scores=(.9, None, None, None))
    packet = replace(packet, evidence=(packet.evidence[0], packet.evidence[0]))
    result = make_algorithm('M7').update(packet)
    assert result.decision == 'UNKNOWN'
    assert result.evidence_coverage == 0


def test_unknown_location_with_explicit_event_cannot_trigger_override():
    packet = bundle(scores=(1.,)*4, location=None, event_id='case', validated=True)
    result = make_algorithm('M7').update(packet)
    assert result.association_uncertain
    assert not result.override_triggered


def test_structured_output_has_explanation_and_timing():
    row = make_algorithm('M7').update(bundle()).to_dict()
    required = {'algorithm', 'version', 'incident_id', 'timestamp', 'raw_scores',
                'effective_weights', 'reliability_scores', 'evidence_coverage',
                'instantaneous_score', 'temporal_score', 'decision', 'override_triggered',
                'missing_evidence', 'explanation', 'processing_latency_ms'}
    assert required <= row.keys()
    assert row['processing_latency_ms'] >= 0


@pytest.mark.parametrize('changes', [
    {'weights': (.1,.1,.1,.1)}, {'weights': (-.1,.3,.4,.4)},
    {'weights': (nan,.2,.2,.25)}, {'tau': 0}, {'tau': inf},
    {'min_coverage': -.1}, {'min_reliability': 1.1},
    {'thresholds': (.8,.6,.4)}, {'persistence': -1},
    {'hysteresis': -1}, {'cooldown': -1}, {'max_age': 0},
])
def test_invalid_configuration_rejected(changes):
    with pytest.raises((ValueError, TypeError)):
        FusionConfig(**changes)


def test_untrained_logistic_is_explicit():
    with pytest.raises((ValueError, RuntimeError)):
        make_algorithm('M6')


def test_unknown_algorithm_rejected():
    with pytest.raises((ValueError, KeyError)):
        make_algorithm('not-a-method')


def test_trained_logistic_uses_common_validation():
    from kresna.fusion.logistic import LogisticModel
    model = LogisticModel((0.,)*12, 0.)
    algorithm = make_algorithm('M6', model=model)
    assert algorithm.update(bundle()).instantaneous_score == pytest.approx(.5)
    invalid = replace(bundle(1.), evidence=tuple(replace(e, quality=0.) for e in bundle(1.).evidence))
    assert algorithm.update(invalid).decision == 'UNKNOWN'


def test_measured_quality_adapter_does_not_invent_measurements():
    from kresna.fusion.adapters import MeasuredQuality
    quality = MeasuredQuality(('sharpness', 'illumination'))
    assert quality.quality({'sharpness': .8, 'illumination': .5}) == pytest.approx(.4)
    assert quality.quality({'sharpness': .8}) is None
    assert quality.quality({'sharpness': .8, 'illumination': 0.}) == 0.
    with pytest.raises(ValueError):
        quality.quality({'sharpness': 1.2, 'illumination': .5})
    with pytest.raises(ValueError):
        MeasuredQuality(('same', 'same'))
