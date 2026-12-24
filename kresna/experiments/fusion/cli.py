"""Opt-in fusion experiment CLI, separate from camera operation."""
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

from kresna.fusion import FusionConfig
from .evaluator import compare
from .io import encode, read_stream, write_stream
from .parameter_search import sweep
from .plots import plot
from .scenarios import generate


def add_parser(subparsers):
    parser = subparsers.add_parser('fusion', help='Run opt-in synthetic fusion laboratory')
    commands = parser.add_subparsers(dest='fusion_command', required=True)
    for name in ('simulate', 'compare', 'benchmark', 'evaluate', 'ablation', 'sweep'):
        command = commands.add_parser(name)
        command.add_argument('--seed', type=int, default=2026)
        command.add_argument('--input', type=Path, help='Scenario envelopes: CSV, JSON or JSONL')
        command.add_argument('--output', type=Path, help='New output directory (or stream path for simulate)')
        command.add_argument('--config', type=Path, help='FusionConfig fields in a JSON object')
        command.add_argument('--model', type=Path, help='Trusted logistic model JSON for optional M6')
        command.add_argument('--algorithms', default='M0,M1,M2,M3,M4,M5,M7')
        command.add_argument('--scenario', help='Comma-separated scenario IDs')
        command.add_argument('--plots', action='store_true', help='Export figures using optional matplotlib')
        if name == 'sweep':
            command.add_argument('--grid', type=Path, required=True,
                                 help='JSON object of parameter names and candidate arrays')
    return parser


def _write_json(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def _summary(path, results):
    columns = ['algorithm', 'precision', 'recall', 'f1', 'false_positive_rate',
               'false_negative_rate', 'false_alarms_per_hour', 'median_alert_latency_s',
               'p95_alert_latency_s', 'duplicate_alert_rate', 'state_transitions_per_minute',
               'median_recovery_s', 'execution_mean_ms', 'execution_p95_ms',
               'cpu_one_core_percent', 'python_peak_traced_bytes', 'parameters']
    with path.open('x', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for result in results:
            row = {**result, 'parameters': json.dumps(result.get('parameters', {}), sort_keys=True)}
            writer.writerow(row)


def run(args):
    scenarios = read_stream(args.input) if args.input else generate(args.seed)
    if args.scenario:
        wanted = set(args.scenario.split(','))
        scenarios = [s for s in scenarios if s.scenario_id in wanted]
    if not scenarios:
        raise ValueError('No scenarios selected')
    if len({s.scenario_id for s in scenarios}) != len(scenarios):
        raise ValueError('Scenario IDs must be unique')
    config_values = json.loads(args.config.read_text(encoding='utf-8-sig')) if args.config else {}
    if 'fusion' in config_values:
        # Invoking the laboratory is explicit opt-in; this does not enable live fusion.
        section = config_values['fusion']
        config_values = config_values.get('parameters', section.get('parameters',
                                        {k: v for k, v in section.items()
                                         if k not in ('enabled', 'experimental', 'algorithm')}))
    for key in ('weights', 'thresholds'):
        if key in config_values:
            config_values[key] = tuple(config_values[key])
    config = FusionConfig(**config_values)
    model = None
    if args.model:
        from kresna.fusion.logistic import LogisticModel
        model = LogisticModel.load(args.model)
    output = args.output or Path('artifacts/fusion') / args.fusion_command
    if args.fusion_command == 'simulate':
        if output.suffix.lower() not in ('.csv', '.json', '.jsonl'):
            output.mkdir(parents=True, exist_ok=True)
            output = output / 'scenarios.json'
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
        write_stream(output, scenarios)
        print(f'Wrote {len(scenarios)} explicitly synthetic scenarios to {output}'
              if all(s.synthetic for s in scenarios) else f'Wrote {len(scenarios)} scenarios to {output}')
        return 0
    output.mkdir(parents=True, exist_ok=True)
    for filename in ('results.json', 'summary.csv', 'manifest.json'):
        if (output / filename).exists():
            raise ValueError('Use a new output directory; existing results are preserved')
    names = args.algorithms.split(',')
    if args.fusion_command == 'ablation':
        names = [f'A{i}' for i in range(7)]
    if args.fusion_command == 'sweep':
        grid = json.loads(args.grid.read_text(encoding='utf-8-sig'))
        results = sweep(scenarios, grid, algorithm=names[-1], base=config)
    else:
        results = compare(scenarios, config, names, trace=True, model=model)
    _write_json(output / 'results.json', results)
    _summary(output / 'summary.csv', results)
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = 'unavailable'
    manifest = {
        'command': args.fusion_command, 'seed': args.seed, 'python': sys.version,
        'platform': platform.platform(), 'revision_before_result_commit': revision,
        'config': asdict(config), 'algorithms': names,
        'synthetic_only': all(s.synthetic for s in scenarios),
        'scenario_ids': [s.scenario_id for s in scenarios],
        'input_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest() if args.input else None,
        'model_sha256': hashlib.sha256(args.model.read_bytes()).hexdigest() if args.model else None,
        'scenario_data_sha256': hashlib.sha256(json.dumps([encode(s) for s in scenarios],
                                               sort_keys=True, allow_nan=False).encode()).hexdigest(),
        'protocol': 'Same-incident inclusive event interval; unmatched alerts are false alarms; '
                    'negative opportunities are complete incident recordings. No parameter fitting.',
        'timing': 'perf_counter_ns around each update, tracemalloc enabled; CPU process/wall '
                  'ratio is one-core utilization, memory is Python allocations, not process RSS.',
        'plot_status': plot(results, output / 'plots') if args.plots else {'status': 'not requested'},
        'limitations': 'Synthetic mathematical behavior only; not emergency recognition accuracy. '
                       'PR threshold curves use peak event/window scores, separate from alert policy. '
                       'No training, validation fitting, or real-data model selection performed.',
    }
    _write_json(output / 'manifest.json', manifest)
    for result in results:
        print(f"{result['algorithm']}: precision={result['precision']} recall={result['recall']} "
              f"false_alarms/h={result['false_alarms_per_hour']:.3f} "
              f"median_TTFA={result['median_alert_latency_s']}")
    label = ('synthetic proof of concept; no real-world effectiveness claim'
             if manifest['synthetic_only'] else 'uncalibrated recorded-metadata evaluation')
    print(f'Results: {output} ({label})')
    return 0
