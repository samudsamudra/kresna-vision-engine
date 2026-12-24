"""Optional, recording-disjoint logistic baseline; JSON coefficients, no pickle.

Records contain scores, reliability, label and recording_id. Production evidence
validation belongs to the common fusion engine, before this feature adapter.
"""
from dataclasses import dataclass
from itertools import combinations
import json
from math import exp, isfinite
from pathlib import Path

MODALITIES = ('V', 'T', 'A', 'K')


def features(scores, reliability, interactions=False):
    """Zero imputation has separate missing flags; q=0 denotes absent evidence."""
    xs, missing, qs = [], [], []
    for name in MODALITIES:
        x, q = scores.get(name), reliability.get(name, 0.)
        if (type(q) not in (int, float) or not isfinite(q) or not 0 <= q <= 1
                or x is not None and (type(x) not in (int, float)
                                      or not isfinite(x) or not 0 <= x <= 1)):
            raise ValueError('Invalid logistic feature')
        absent = x is None or q == 0
        xs.append(0. if absent else float(x))
        missing.append(float(absent))
        qs.append(0. if absent else float(q))
    return xs + missing + qs + ([xs[i] * xs[j] for i, j in combinations(range(4), 2)]
                                if interactions else [])


@dataclass(frozen=True)
class LogisticModel:
    coefficients: tuple[float, ...]
    intercept: float
    interactions: bool = False
    version: str = '0.1.0-experimental'

    def __post_init__(self):
        if (type(self.interactions) is not bool
                or len(self.coefficients) != (18 if self.interactions else 12)
                or any(type(v) not in (int, float) or not isfinite(v)
                       for v in (*self.coefficients, self.intercept))):
            raise ValueError('Invalid logistic model coefficients')

    def predict(self, scores, reliability):
        row = features(scores, reliability, self.interactions)
        if all(row[4:8]):
            return None
        z = self.intercept + sum(w * x for w, x in zip(self.coefficients, row))
        return 1 / (1 + exp(-z)) if z >= 0 else exp(z) / (1 + exp(z))

    def save(self, path):
        with Path(path).open('x', encoding='utf8') as stream:
            json.dump(dict(coefficients=self.coefficients, intercept=self.intercept,
                           interactions=self.interactions, version=self.version), stream,
                      indent=2, allow_nan=False)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding='utf8'))
        if set(data) != {'coefficients', 'intercept', 'interactions', 'version'}:
            raise ValueError('Unsupported logistic model schema')
        data['coefficients'] = tuple(data['coefficients'])
        return cls(**data)


def calibration_metrics(labels, probabilities, bins=10):
    """Binary Brier score and equal-width, positive-class ECE; no calibration fit."""
    if (type(bins) is not int or bins <= 0 or not labels or len(labels) != len(probabilities)
            or any(type(y) is not int or y not in (0, 1) for y in labels)
            or any(type(p) not in (int, float) or not isfinite(p) or not 0 <= p <= 1
                   for p in probabilities)):
        raise ValueError('Invalid calibration evaluation input')
    brier = sum((p - y) ** 2 for p, y in zip(probabilities, labels)) / len(labels)
    ece = 0.
    reliability_diagram = []
    for index in range(bins):
        members = [(y, p) for y, p in zip(labels, probabilities)
                   if min(int(p * bins), bins - 1) == index]
        if not members:
            continue
        observed = sum(y for y, _ in members) / len(members)
        predicted = sum(p for _, p in members) / len(members)
        ece += len(members) / len(labels) * abs(observed - predicted)
        reliability_diagram.append(dict(bin=index, count=len(members),
                                        observed=observed, predicted=predicted))
    return dict(brier_score=brier, ece=ece, bins=bins, reliability_diagram=reliability_diagram)


def train_model(train_records, validation_records, test_records, *, seed=42, interactions=False):
    """Fit training only. Validation/test report fixed model; no test-driven tuning.

    Caller must also keep people/sites/events disjoint where appropriate. Recording
    IDs alone cannot detect relabelled copies of the same original recording.
    """
    partitions = (train_records, validation_records, test_records)
    groups = []
    matrices = []
    labels = []
    for records in partitions:
        if not records:
            raise ValueError('Three nonempty independent partitions are required')
        if any(not isinstance(r.get('recording_id'), str) or not r['recording_id']
               or type(r.get('label')) is not int or r['label'] not in (0, 1) for r in records):
            raise ValueError('Each record requires a recording_id and binary label')
        groups.append({r['recording_id'] for r in records})
        matrices.append([features(r['scores'], r['reliability'], interactions) for r in records])
        labels.append([r['label'] for r in records])
    if any(a & b for a, b in combinations(groups, 2)):
        raise ValueError('Recording leakage across train/validation/test partitions')
    if set(labels[0]) != {0, 1}:
        raise ValueError('Training requires both classes')
    from sklearn.linear_model import LogisticRegression
    classifier = LogisticRegression(random_state=seed, max_iter=2000, solver='lbfgs')
    classifier.fit(matrices[0], labels[0])
    model = LogisticModel(tuple(map(float, classifier.coef_[0])),
                          float(classifier.intercept_[0]), interactions)
    report = dict(seed=seed, interactions=interactions,
                  protocol='Fixed model fit only on train; disjoint recording identifiers; threshold 0.5',
                  sklearn_version=__import__('sklearn').__version__)
    for name, x, y, group in zip(('train', 'validation', 'test'), matrices, labels, groups):
        probabilities = classifier.predict_proba(x)[:, 1].tolist()
        metrics = calibration_metrics(y, probabilities)
        metrics.update(records=len(y), recordings=len(group),
                       accuracy=sum(int(p >= .5) == label for p, label in zip(probabilities, y)) / len(y))
        report[name] = metrics
    return model, report


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('train', 'validation', 'test'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--interactions', action='store_true')
    args = parser.parse_args()
    if args.model.resolve() == args.report.resolve() or args.model.exists() or args.report.exists():
        parser.error('Use distinct new model and report paths')
    records = [json.loads(path.read_text(encoding='utf8')) for path in (args.train, args.validation, args.test)]
    model, report = train_model(*records, seed=args.seed, interactions=args.interactions)
    model.save(args.model)
    with args.report.open('x', encoding='utf8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
