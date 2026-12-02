"""Content-addressed experiment identity and safe checkpoint reuse."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from retrieval.config import PROJECT_ROOT, RetrievalConfig
from retrieval.model_versions import MODEL_REVISIONS


def fingerprint(value) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def experiment_identity(config: RetrievalConfig, model: dict, *, root: Path = PROJECT_ROOT) -> str:
    """Include source, data, dependency pins and actual index bytes, not just labels."""
    paths = set(root.glob('*.py'))
    for directory in ('pipeline', 'retrieval', 'corpus', 'eval'):
        paths.update((root / directory).glob('*.py'))
    paths.update((root / 'eval' / 'data').glob('*.jsonl'))
    paths.update(root.glob('requirements*.txt'))
    paths.add(root / 'corpus' / 'selection.json')
    paths.update((config.chunks_path, config.manifest_path, config.dense_index_path,
                  config.dense_ids_path, config.sparse_index_path))
    hashes = {}
    for path in sorted(paths):
        if path.is_file():
            with path.open('rb') as handle:
                hashes[str(path.resolve())] = hashlib.file_digest(handle, 'sha256').hexdigest()
        else:
            hashes[str(path.resolve())] = None
    return fingerprint({'schema': 1, 'files': hashes, 'model': model,
                        'retrieval': asdict(config), 'revisions': MODEL_REVISIONS})


def prepare_run(output: Path, identity: str) -> None:
    """Refuse mixed or legacy runs before any paid calls or result overwrites."""
    path = output / 'experiment_identity.json'
    if path.exists():
        if json.loads(path.read_text()).get('identity') == identity:
            return
        raise ValueError('Experiment inputs/configuration/code changed; use a new --output-dir')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output directory has unverified legacy results; use a new --output-dir')
    output.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'identity': identity, 'schema': 1}) + '\n')
