"""Explicit external inputs and atomic, fingerprinted run directories."""
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def code_hashes():
    root = Path(__file__).resolve().parent.parent
    paths = sorted((root/'coras').glob('*.py'))
    return {str(p.relative_to(root)): sha256(p) for p in paths}


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    try:
        with temporary.open('wb') as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save(path, **arrays):
    atomic(path, lambda f: np.savez_compressed(f, **arrays))


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def write_json(path, value):
    atomic(path, lambda f: f.write((json.dumps(value, indent=2, allow_nan=False)+'\n').encode()))


@contextmanager
def run_directory(path, protocol, resume):
    # flock is available on the Linux target and the macOS development machine.
    import fcntl
    path = Path(path).resolve()
    existed = path.exists()
    if existed and not resume:
        raise FileExistsError(f'Output exists: {path}; choose a new directory or use --resume')
    path.mkdir(parents=True, exist_ok=True)
    with (path/'.lock').open('a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another process owns {path}') from exc
        try:
            record = path/'protocol.json'
            if record.exists():
                if json.loads(record.read_text()) != protocol:
                    raise ValueError('Input, protocol, environment, or source changed; use a new output directory')
            elif existed:
                raise ValueError('Cannot resume an existing directory without protocol.json')
            else:
                write_json(record, protocol)
            yield path
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def local_path(root, relative):
    root = Path(root).resolve()
    path = (root/relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f'Manifest must contain paths relative to --data-root: {relative}')
    return path


def load_cache(directory, calibration_limit=None, query_limit=None):
    directory = Path(directory).resolve()
    with (directory/'manifest.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError('Empty manifest')
    identities = [(r['source_split'], int(r['source_index'])) for r in rows]
    if len(set(identities)) != len(rows) or any(i < 0 for _, i in identities):
        raise ValueError('Duplicate or invalid physical source identities')
    if any(source not in ('train', 'test') for source, _ in identities):
        raise ValueError('Only explicit Fashion-MNIST train/test source identities are supported')
    result = {'rows': rows}
    for key, filename in [('loss', 'loss_mse.npy'), ('raw_loss', 'loss_raw_mse.npy'),
                          ('recon', 'recon_features.npy'), ('theta', 'theta_grid.npy')]:
        result[key] = np.load(directory/filename, mmap_mode='r', allow_pickle=False)
    if any(result[k].shape != (len(rows), 32) for k in ('loss', 'raw_loss')):
        raise ValueError('Expected loss tables with shape (images, 32)')
    if result['recon'].ndim != 3 or result['recon'].shape[:2] != (len(rows), 32) or result['recon'].shape[2] != 13:
        raise ValueError('Expected the original 13-feature reconstruction cache')
    np.testing.assert_array_equal(result['theta'], (np.arange(32)+1)/32)
    for key in ('loss', 'raw_loss', 'recon'):
        if not np.isfinite(result[key]).all():
            raise ValueError(f'Nonfinite cache values: {key}')
    if any((result[k] < 0).any() for k in ('loss', 'raw_loss')):
        raise ValueError('Losses must be nonnegative')
    for name, role, limit in [('calibration', 'calibration', calibration_limit), ('query', 'test', query_limit)]:
        indices = np.array([i for i, row in enumerate(rows) if row['split_role'] == role], np.int32)
        if limit is not None:
            if not 0 < limit <= len(indices):
                raise ValueError(f'Invalid {name} limit: {limit}')
            indices = indices[:limit]
        if len(indices) < (2 if name == 'calibration' else 1):
            raise ValueError(f'Insufficient {name} rows')
        result[name] = indices
    result['hashes'] = {name: sha256(directory/name) for name in
                        ('manifest.csv', 'loss_mse.npy', 'loss_raw_mse.npy', 'recon_features.npy', 'theta_grid.npy')}
    result['metadata'] = json.loads((directory/'metadata.json').read_text())
    result['hashes']['metadata.json'] = sha256(directory/'metadata.json')
    return result


def oracle(loss, threshold=.003):
    hits = np.asarray(loss) <= threshold
    return np.where(hits.any(axis=1), hits.argmax(axis=1), 31).astype(np.int32), hits.any(axis=1)


def environment():
    import platform
    import scipy
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                system=platform.system(), machine=platform.machine())
