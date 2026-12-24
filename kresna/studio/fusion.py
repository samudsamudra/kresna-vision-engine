"""Load a separately supplied experimental package without copying it into main."""
import importlib
import importlib.util
from pathlib import Path
import sys


def load_fusion(directory=None):
    if directory:
        path = Path(directory).resolve()
        spec = importlib.util.spec_from_file_location('_studio_external_fusion', path / '__init__.py',
                                                     submodule_search_locations=[str(path)])
        if spec is None or spec.loader is None:
            raise ValueError('Invalid external fusion package')
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    try:
        return importlib.import_module('kresna.fusion')
    except ModuleNotFoundError as exc:
        if exc.name != 'kresna.fusion':
            raise
        return None


class BehaviorFusion:
    """Only V is populated: Behavior.score already includes temporal heuristics.

    Keypoint reliability is measured by Behavior. No acoustic evidence, second
    temporal score, or source-validation assertion is fabricated.
    """
    def __init__(self, module, name):
        self.module = module
        self.engine = module.make_algorithm(name)
        self.last_seen = {}

    def update(self, timestamp, session, analysis, model):
        output = {}
        for track_id, item in analysis.items():
            incident = f'studio-{session}-{item.generation}-{track_id}'
            evidence = self.module.Evidence('V', item.score, timestamp, 'STUDIO-camera',
                location='STUDIO', event_id=incident, quality=item.features['reliability'],
                source='kresna-behavior', model_version=Path(model).name,
                observation_id=f'{incident}-{timestamp}')
            bundle = self.module.EvidenceBundle(incident, timestamp, (evidence,), location='STUDIO')
            output[track_id] = self.engine.update(bundle).to_dict()
            self.last_seen[incident] = timestamp
        # Preserve short tracking gaps without accumulating unbounded history.
        retention = getattr(getattr(self.engine, 'config', None), 'reset_after', 5.)
        for incident, last in list(self.last_seen.items()):
            if timestamp - last > retention:
                if hasattr(self.engine, 'release'):
                    self.engine.release(incident)
                del self.last_seen[incident]
        return output
