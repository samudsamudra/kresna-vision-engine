"""Portable laboratory interchange formats. No recordings or images."""
import csv
import json
from dataclasses import asdict
from pathlib import Path

from kresna.fusion import Evidence, EvidenceBundle
from .scenarios import Event, Scenario


def encode(scenario):
    return asdict(scenario)


def decode(row):
    bundles = tuple(EvidenceBundle(**{**bundle, 'evidence': tuple(
        Evidence(**entry) for entry in bundle['evidence'])}) for bundle in row['bundles'])
    scenario = Scenario(row['scenario_id'], row['name'], bundles,
                        tuple(Event(**event) for event in row.get('events', [])),
                        row.get('duration', 12.), row.get('synthetic', False))
    from .evaluator import validate_annotations
    validate_annotations(scenario)
    return scenario


def write_stream(path, scenarios):
    path = Path(path)
    if path.suffix == '.csv':
        with path.open('x', encoding='utf8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['scenario_id', 'name', 'duration',
                                                       'synthetic', 'events', 'bundles'])
            writer.writeheader()
            for scenario in scenarios:
                row = encode(scenario)
                for key in ('events', 'bundles'):
                    row[key] = json.dumps(row[key], allow_nan=False)
                writer.writerow(row)
    else:
        with path.open('x', encoding='utf8') as stream:
            if path.suffix == '.jsonl':
                for scenario in scenarios:
                    stream.write(json.dumps(encode(scenario), allow_nan=False) + '\n')
            else:
                json.dump([encode(s) for s in scenarios], stream, indent=2, allow_nan=False)


def read_stream(path):
    path = Path(path)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        if path.suffix == '.csv':
            rows = list(csv.DictReader(stream))
            for row in rows:
                row['duration'] = float(row['duration'])
                row['synthetic'] = row['synthetic'].lower() == 'true'
                for key in ('events', 'bundles'):
                    row[key] = json.loads(row[key])
        elif path.suffix == '.jsonl':
            rows = [json.loads(line) for line in stream if line.strip()]
        else:
            rows = json.load(stream)
    return [decode(row) for row in rows]
