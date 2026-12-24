"""Explicit Cartesian sweeps; never select parameters on test recordings."""
from dataclasses import replace
from itertools import product
from kresna.fusion import FusionConfig
from .evaluator import evaluate


def sweep(scenarios, grid, algorithm='M7', base=None):
    keys = list(grid)
    if not keys or any(not isinstance(values, list) or not values for values in grid.values()):
        raise ValueError('Sweep grid must map parameter names to nonempty arrays')
    if any(key not in FusionConfig.__dataclass_fields__ for key in keys):
        raise ValueError('Unknown fusion configuration field')
    results = []
    for values in product(*(grid[key] for key in keys)):
        params = dict(zip(keys, values))
        for key in ('weights', 'thresholds'):
            if key in params:
                params[key] = tuple(params[key])
        result = evaluate(algorithm, scenarios, replace(base or FusionConfig(), **params))
        result['parameters'] = params
        results.append(result)
    return results
