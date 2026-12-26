"""Opt-in checkpoints for resuming and inspecting the full cleanup pipeline."""

from hashlib import sha256
from pathlib import Path
import json
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image


CHECKPOINT_SCHEMA = 2


def json_data(value):
    if isinstance(value, dict):
        return {json_data(key): json_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_data(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


class CleanupCheckpoints:
    def __init__(self, directory, image, settings, implementation):
        source = Path(__file__).parent
        digest = sha256(np.asarray(image).tobytes())
        options = {'schema': CHECKPOINT_SCHEMA, 'size': list(image.size), **settings}
        digest.update(json.dumps(options, sort_keys=True).encode())
        for name in implementation:
            digest.update((source / name).read_bytes())
        self.directory = Path(directory) / digest.hexdigest()[:24]
        self.directory.mkdir(parents=True, exist_ok=True)
        self.write_json(self.directory / 'settings.json', options)

    @staticmethod
    def write_atomic(path, write):
        with NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', delete=False) as handle:
            temporary = Path(handle.name)
            try:
                write(handle)
                handle.flush()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    @classmethod
    def write_json(cls, path, data):
        encoded = (json.dumps(json_data(data), indent=2) + '\n').encode()
        cls.write_atomic(path, lambda handle: handle.write(encoded))

    def load(self, stage):
        base = self.directory / stage
        record = base.with_suffix('.json')
        if not record.exists():
            return None
        try:
            payload = json.loads(record.read_text())
            with Image.open(base.with_suffix('.png')) as image:
                restored = image.convert('RGBA')
            if payload['rgba_sha256'] != sha256(restored.tobytes()).hexdigest():
                return None
            return restored, payload['details']
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def save(self, stage, image, details, *, before=None, owners=None, seam=None):
        base = self.directory / stage
        record = base.with_suffix('.json')
        record.unlink(missing_ok=True)
        self.write_atomic(base.with_suffix('.png'), lambda handle: image.save(handle, format='PNG'))
        if owners is not None:
            self.write_atomic(base.with_name(base.name + '-owners.npy'),
                              lambda handle: np.save(handle, owners.labels, allow_pickle=False))
        if seam is not None and seam.any():
            Image.fromarray(seam.astype(np.uint8) * 255).save(base.with_name(base.name + '-seam.png'))
        if before is not None and image.size == before.size:
            after = np.asarray(image)
            previous = np.asarray(before)
            removed = (previous[..., 3] > 0) & (after[..., 3] == 0)
            added = (after[..., 3] > 0) & (previous[..., 3] == 0)
            if removed.any() or added.any():
                overlay = after.copy()
                overlay[removed] = (255, 0, 127, 255)
                overlay[added] = (0, 186, 221, 255)
                Image.fromarray(overlay).save(base.with_name(base.name + '-changes.png'))
        self.write_json(record, {'rgba_sha256': sha256(image.tobytes()).hexdigest(), 'details': details})

    def failure(self, stage, error):
        self.write_json(self.directory / 'last-failure.json', {'stage': stage, 'error': str(error)})

    def complete(self):
        (self.directory / 'last-failure.json').unlink(missing_ok=True)
