"""Export ordinary matplotlib research figures, when the optional package exists."""
from pathlib import Path


def plot(results, directory):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return {'status': 'pending', 'reason': 'Optional matplotlib is not installed'}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for filename, x, y, xlabel, ylabel in (
        ('precision_recall.png', 'recall', 'precision', 'Recall', 'Precision'),
        ('false_alarms_recall.png', 'recall', 'false_alarms_per_hour', 'Recall', 'False alarms/hour'),
        ('ttfa_false_alarm.png', 'false_alarms_per_hour', 'median_alert_latency_s', 'False alarms/hour', 'Median TTFA (s)'),
    ):
        fig, ax = plt.subplots()
        for result in results:
            if result[x] is not None and result[y] is not None:
                ax.scatter(result[x], result[y], label=result['algorithm'])
        ax.set(xlabel=xlabel, ylabel=ylabel, title='Synthetic laboratory only')
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / filename, dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots()
    for result in results:
        curve = result['precision_recall_curve']
        points = [(r['recall'], r['precision']) for r in curve
                  if r['recall'] is not None and r['precision'] is not None]
        if points:
            ax.plot(*zip(*points), label=result['algorithm'])
    ax.set(xlabel='Event peak-score recall', ylabel='Event peak-score precision',
           title='Threshold curve; separate from emitted-alert metrics')
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / 'threshold_pr_curve.png', dpi=160)
    plt.close(fig)
    traces = [(r['algorithm'], r.get('trace', [])) for r in results]
    if any(rows for _, rows in traces):
        fig, ax = plt.subplots()
        for name, rows in traces:
            points = [(r['timestamp'], r['temporal_score']) for r in rows
                      if r['scenario_id'] == 'S02' and r.get('temporal_score') is not None]
            if points:
                ax.plot(*zip(*points), label=name)
        ax.set(xlabel='Time (s)', ylabel='Temporal score', title='S02 synthetic transient spike')
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / 'temporal_stability.png', dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots()
    for result in results:
        selected = [r for r in result['scenario_results'] if r['scenario_id'] in ('S12', 'S13', 'S15', 'S16')]
        ax.plot([r['scenario_id'] for r in selected], [r['missed_events'] for r in selected], marker='o', label=result['algorithm'])
    ax.set(xlabel='Synthetic degradation scenario', ylabel='Missed events', title='Missing/degraded sensor behavior')
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / 'sensor_degradation.png', dpi=160)
    plt.close(fig)
    return {'status': 'complete', 'directory': str(directory)}
