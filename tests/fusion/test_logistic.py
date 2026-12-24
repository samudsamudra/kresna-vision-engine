"""The optional trainable baseline preserves absence and dataset boundaries."""
import pytest

from kresna.fusion.logistic import LogisticModel, calibration_metrics, features, train_model


def test_features_distinguish_zero_from_missing():
    row = features({'V': 0., 'T': .8}, {'V': 1., 'T': .5})
    assert row == [0., .8, 0., 0., 0., 0., 1., 1., 1., .5, 0., 0.]
    assert len(features({}, {}, interactions=True)) == 18


def test_serialization_and_stable_sigmoid(tmp_path):
    model = LogisticModel((0.,)*12, 1000.)
    path = tmp_path/'model.json'
    model.save(path)
    loaded = LogisticModel.load(path)
    assert loaded == model
    assert loaded.predict({'V': .2}, {'V': 1.}) == 1.
    assert LogisticModel((0.,)*12, -1000.).predict({'V': .2}, {'V': 1.}) == 0.
    assert loaded.predict({}, {}) is None
    with pytest.raises(FileExistsError):
        model.save(path)


def test_calibration_metrics_known_values():
    result = calibration_metrics([0, 1], [.1, .9])
    assert result['brier_score'] == pytest.approx(.01)
    assert result['ece'] == pytest.approx(.1)
    assert sum(row['count'] for row in result['reliability_diagram']) == 2


def test_recording_leakage_rejected_before_training():
    records = [dict(recording_id='same-recording', scores={'V': .8},
                    reliability={'V': 1.}, label=y) for y in (0, 1)]
    with pytest.raises(ValueError, match='leakage'):
        train_model(records, records, records)


@pytest.mark.parametrize('labels,probabilities', [([], []), ([0], [.1,.2]), ([2], [.1]), ([0], [1.2])])
def test_invalid_calibration_input(labels, probabilities):
    with pytest.raises(ValueError):
        calibration_metrics(labels, probabilities)


@pytest.mark.parametrize('coefficients,intercept', [((0.,)*11, 0.), ((float('nan'),)*12, 0.), ((0.,)*12, float('inf'))])
def test_invalid_coefficients(coefficients, intercept):
    with pytest.raises(ValueError):
        LogisticModel(coefficients, intercept)
