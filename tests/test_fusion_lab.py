from dataclasses import replace

import pytest

from kresna.fusion import Evidence, EvidenceBundle, FusionConfig
from kresna.experiments.fusion.evaluator import evaluate, validate_annotations
from kresna.experiments.fusion.io import read_stream, write_stream
from kresna.experiments.fusion.scenarios import Event, Scenario, generate


def test_reproducible_25_scenario_suite():
    first, second = generate(42), generate(42)
    assert len(first) == 25
    assert first == second
    assert first != generate(43)
    for scenario in first:
        validate_annotations(scenario)


@pytest.mark.parametrize('extension', ['.csv', '.json', '.jsonl'])
def test_stream_round_trip_preserves_missing_and_metadata(tmp_path, extension):
    original = generate(42)[:2]
    path = tmp_path / ('stream' + extension)
    write_stream(path, original)
    assert read_stream(path) == original
    with pytest.raises(FileExistsError):
        write_stream(path, original)


def test_reject_overlapping_annotation_prevents_double_matching():
    scenario = generate()[5]
    overlap = Event(scenario.events[0].incident_id, 7, 9)
    with pytest.raises(ValueError, match='nonoverlapping'):
        validate_annotations(replace(scenario, events=scenario.events + (overlap,)))


def test_unmatched_positive_recording_alert_is_false_alarm():
    incident = 'independent'
    bundles = []
    for i, score in enumerate((.9, .1, .9, .1, .9)):
        evidence = tuple(Evidence(m, score, float(i), 'synthetic', event_id=incident,
                                  observation_id=f'{m}-{i}') for m in 'VTAK')
        bundles.append(EvidenceBundle(incident, float(i), evidence))
    scenario = Scenario('fixture', 'synthetic matching fixture', tuple(bundles),
                        (Event(incident, 1.5, 3),), duration=5)
    result = evaluate('M3', [scenario], FusionConfig(cooldown=0))
    assert result['event_confusion']['tp'] == 1
    assert result['false_alarms'] >= 1
    assert result['precision'] < 1
    assert result['ttfa_seconds'] == [.5]


def test_no_observations_is_not_a_negative_example():
    with pytest.raises(ValueError, match='observations'):
        evaluate('M3', [Scenario('empty', 'empty', (), (), 5)])
