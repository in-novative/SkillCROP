#!/usr/bin/env python3
"""SRA-Bench end-to-end evaluation using a verified, precomputed retrieval embedding cache.

Standalone implementation: no imports from another experiment or shared local package.
Data, local model snapshots and (for agents) official evaluation sources remain external.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
from dataclasses import dataclass
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
import argparse
import csv
import traceback
import copy
from functools import partial
import signal
from types import SimpleNamespace
from collections import Counter, deque
import importlib.util
import socket
import subprocess

BUNDLE = Path(__file__).resolve().parent.parent


# ========================================================================
# File integrity, environment and run locking
# ========================================================================

_WINDOWS = os.name == 'nt'


def atomic_replace(temporary, destination):
    # OneDrive/antivirus can briefly deny replacement immediately after closing a file.
    # Retry the same atomic operation; never delete the destination or fall back to partial writes.
    for attempt in range(8):
        try:
            Path(temporary).replace(destination)
            return
        except PermissionError:
            if not _WINDOWS or attempt == 7:
                raise
            time.sleep(0.02 * 2 ** min(attempt, 4))


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    atomic_replace(tmp, path)


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    atomic_replace(tmp, path)


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def save_npz(path, **arrays):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    atomic_replace(tmp, path)


def code_hash():
    # Only this file belongs to this experiment's implementation.
    return file_hash(Path(__file__).resolve())


def environment():
    versions = {}
    for name in ['numpy', 'scipy', 'scikit-learn', 'torch', 'transformers',
                 'sentence-transformers', 'openai', 'vllm', 'threadpoolctl']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    all_packages = {}
    for distribution in importlib.metadata.distributions():
        if distribution.metadata.get('Name'):
            all_packages.setdefault(distribution.metadata['Name'], distribution.version)
    return {'python': sys.version, 'platform': platform.platform(), 'packages': versions, 'all_packages': all_packages,
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}


def save_environment(root):
    value = environment()
    identity = digest(value)
    history = Path(root) / 'environments' / f'{identity}.json'
    if not history.exists():
        write_json(history, value)
    write_json(Path(root) / 'environment.json', value)
    return identity


@contextmanager
def run_lock(root):
    path = Path(root) / '.running.lock'
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f'Run already locked: {path}. Check the recorded PID before removing a stale lock.')
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps({'pid': os.getpid(), 'created_utc': now()}))
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def log(message):
    print(f'[{now()}] {message}', flush=True)


# ========================================================================
# Original data loading and deterministic split
# ========================================================================

SRA_DOMAINS = {'theoremqa': 747, 'logicbench': 760, 'toolqa': 1430,
               'champ': 223, 'medcalcbench': 1100, 'bigcodebench': 1140}


@dataclass
class Dataset:
    name: str
    skills: list[dict]
    queries: list[dict]
    gold: list[set[int]]
    sources: dict

    @property
    def skill_ids(self):
        return [s['skill_id'] for s in self.skills]

    @property
    def query_ids(self):
        return [q['query_id'] for q in self.queries]

    @property
    def domains(self):
        return [q['domain'] for q in self.queries]

    @property
    def fingerprint(self):
        return digest({'name': self.name, 'sources': self.sources,
                       'skill_ids': self.skill_ids, 'query_ids': self.query_ids,
                       'gold': [sorted(g) for g in self.gold], 'normalizer_version': 1})


def text(skill):
    return '\n'.join(str(skill.get(k) or '').strip() for k in ['name', 'description', 'content']).strip()


def load_dataset(name, data_root, allow_small=False):
    data_root = Path(data_root)
    sources = {}

    def register(path):
        sources[path.relative_to(data_root).as_posix()] = file_hash(path)
        return path

    if name == 'sra_bench':
        root = data_root
        original = read_json(register(root / 'corpus' / 'corpus.json'))
        skills = [{'skill_id': str(s['skill_id']), 'text': text(s), 'domain': ''} for s in original]
        raw_queries = []
        for domain, count in SRA_DOMAINS.items():
            rows = read_json(register(root / 'instances' / f'{domain}.json'))
            if not allow_small and len(rows) != count:
                raise ValueError(f'{domain}: expected {count}, got {len(rows)}')
            for q in rows:
                if q['dataset'] != domain:
                    raise ValueError(f'Wrong domain for {q["instance_id"]}')
                raw_queries.append({'query_id': str(q['instance_id']), 'text': str(q['question']),
                                    'domain': domain, 'domains': [domain],
                                    'skill_ids': [str(s) for s in q['skill_annotations']]})
        if not allow_small and len(skills) != 26262:
            raise ValueError(f'SRA expected 26262 skills, got {len(skills)}')
    elif name == 'skillret':
        root = data_root
        original = list(read_jsonl(register(root / 'skills' / 'test.jsonl')))
        skills = []
        for s in original:
            if not s.get('domain'):
                raise ValueError(f'SkillRet domain missing: {s["id"]}')
            skills.append({'skill_id': str(s['id']), 'domain': str(s['domain']),
                           'text': text({'name': s.get('name'), 'description': s.get('description'),
                                         'content': s.get('skill_md') or s.get('body') or ''})})
        skill_domains = {s['skill_id']: s['domain'] for s in skills}
        raw = list(read_jsonl(register(root / 'queries' / 'test.jsonl')))
        qids = {str(q['id']) for q in raw}
        qrels = {qid: set() for qid in qids}
        for rel in read_jsonl(register(root / 'qrels' / 'test.jsonl')):
            qid, sid = str(rel['query_id']), str(rel['skill_id'])
            if qid not in qids or sid not in skill_domains:
                raise ValueError(f'Unknown qrel reference: {qid}, {sid}')
            if float(rel['relevance']) > 0:
                qrels[qid].add(sid)
        raw_queries = []
        for q in raw:
            gold = qrels[str(q['id'])]
            primary = next((str(s) for s in q.get('skill_ids', []) if str(s) in gold), None)
            primary = primary or next(iter(sorted(gold)), None)
            if primary is None:
                raise ValueError(f'No positive qrel for {q["id"]}')
            raw_queries.append({'query_id': str(q['id']), 'text': str(q['query']),
                                'domain': skill_domains[primary],
                                'domains': sorted({skill_domains[s] for s in gold}),
                                'skill_ids': sorted(gold)})
        if not allow_small and (len(skills), len(raw_queries), len(set(skill_domains.values()))) != (6006, 4392, 13):
            raise ValueError('SkillRet must have 6006 test skills, 4392 queries, 13 domains')
    else:
        raise ValueError(f'Unknown dataset {name}')
    skills.sort(key=lambda s: s['skill_id'])
    raw_queries.sort(key=lambda q: q['query_id'])
    ids = [s['skill_id'] for s in skills]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate skill IDs')
    query_ids = [q['query_id'] for q in raw_queries]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError('Duplicate query IDs; dataset-wide IDs are required')
    index = {sid: i for i, sid in enumerate(ids)}
    gold = []
    queries = []
    for q in raw_queries:
        relevant = q.pop('skill_ids')
        if not relevant or any(s not in index for s in relevant):
            raise ValueError(f'Invalid gold references: {q["query_id"]}')
        if not q['text'].strip():
            raise ValueError(f'Empty query: {q["query_id"]}')
        gold.append({index[s] for s in relevant})
        queries.append(q)
    if any(not s['text'] for s in skills):
        raise ValueError('Empty skill text')
    return Dataset(name, skills, queries, gold, sources)


def make_split(dataset, ratio=0.1, seed=42):
    n = len(dataset.queries)
    count = int(np.floor(n * ratio))
    if not 0 < count < n:
        raise ValueError('Calibration ratio must leave nonempty calibration and test sets')
    permutation = np.random.RandomState(seed).permutation(n)
    cal, test = np.sort(permutation[:count]), np.sort(permutation[count:])
    manifest = {'seed': seed, 'ratio': ratio, 'rng': 'numpy.random.RandomState',
                'ordering': 'lexicographic string IDs', 'data_hash': dataset.fingerprint,
                'calibration_indices': cal.tolist(), 'test_indices': test.tolist(),
                'calibration_query_ids': [dataset.query_ids[i] for i in cal],
                'test_query_ids': [dataset.query_ids[i] for i in test]}
    manifest['split_hash'] = digest(manifest)
    return cal, test, manifest


def save_normalized(dataset, root, manifest):
    root = Path(root)
    write_jsonl(root / 'normalized' / 'skills.jsonl', dataset.skills)
    # These encoding inputs contain no relevance labels or evaluation answers.
    write_jsonl(root / 'normalized' / 'queries.jsonl',
                ({'query_id': q['query_id'], 'text': q['text']} for q in dataset.queries))
    write_jsonl(root / 'normalized' / 'qrels.jsonl',
                ({'query_id': q['query_id'], 'skill_ids': [dataset.skill_ids[j] for j in sorted(g)],
                  'domain': q['domain'], 'domains': q['domains']}
                 for q, g in zip(dataset.queries, dataset.gold)))
    write_json(root / 'split.json', manifest)
    write_json(root / 'data.json', {'dataset': dataset.name, 'data_hash': dataset.fingerprint,
                                   'skills': len(dataset.skills), 'queries': len(dataset.queries),
                                   'source_hashes': dataset.sources,
                                   'skillret_domain_rule': 'domain of first positive skill in original skill_ids; sorted gold fallback'})


# ========================================================================
# Exact ranking and retrieval metrics
# ========================================================================

METRICS = ['MAP', 'MRR@10', 'R@1', 'R@10', 'R@50', 'nDCG@10']


def normalize(array):
    array = np.asarray(array)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if not np.isfinite(array).all() or np.any(norms < 1e-12):
        raise ValueError('Non-finite or zero-norm retrieval vector')
    return (array / norms).astype(np.float32)


def stable_topk(scores, k):
    """Tie order is corpus row order, which loaders sort by string skill ID."""
    scores = np.asarray(scores)
    k = min(int(k), scores.shape[1])
    if k < 1 or np.isnan(scores).any():
        raise ValueError('Invalid ranking depth or NaN scores')
    indices = np.empty((len(scores), k), dtype=np.int64)
    values = np.empty((len(scores), k), dtype=np.float32)
    thresholds = np.partition(scores, scores.shape[1] - k, axis=1)[:, -k]
    for i, row in enumerate(scores):
        candidates = np.flatnonzero(row >= thresholds[i])
        chosen = candidates[np.lexsort((candidates, -row[candidates]))[:k]]
        indices[i], values[i] = chosen, row[chosen]
    return indices, values


def dense_rank(queries, skills, k, devices=(), block_size=128, column_penalty=None,
               row_penalty=None, multiplier=1.0):
    queries, skills = normalize(queries), normalize(skills)
    n, depth = len(queries), min(k, len(skills))
    rankings = np.empty((n, depth), dtype=np.int64)
    values = np.empty((n, depth), dtype=np.float32)

    def work(worker, device):
        torch = None
        if device is not None:
            import torch
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            target = torch.device(f'cuda:{device}')
            skill_tensor = torch.as_tensor(skills, device=target)
        for start in range(worker * block_size, n, max(1, len(devices)) * block_size):
            end = min(start + block_size, n)
            if device is None:
                scores = queries[start:end] @ skills.T
            else:
                with torch.inference_mode():
                    scores = (torch.as_tensor(queries[start:end], device=target) @ skill_tensor.T).cpu().numpy()
            scores *= multiplier
            if column_penalty is not None:
                scores -= np.asarray(column_penalty)[None, :]
            if row_penalty is not None:
                scores -= np.asarray(row_penalty)[start:end, None]
            idx, val = stable_topk(scores, depth)
            rankings[start:end], values[start:end] = idx, val

    if devices:
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            futures = [pool.submit(work, i, device) for i, device in enumerate(devices)]
            for future in futures:
                future.result()
    else:
        work(0, None)
    return rankings, values


class LexicalIndex:
    def __init__(self, texts, method):
        from scipy import sparse
        from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
        token = r'(?u)[a-z0-9]+'
        self.method = method
        if method == 'tfidf':
            self.vectorizer = TfidfVectorizer(token_pattern=token, lowercase=True,
                                             sublinear_tf=False, smooth_idf=True, dtype=np.float32)
            self.matrix = self.vectorizer.fit_transform(texts).tocsr()
        elif method == 'bm25':
            self.vectorizer = CountVectorizer(token_pattern=token, lowercase=True, dtype=np.float32)
            counts = self.vectorizer.fit_transform(texts).tocsr()
            n = counts.shape[0]
            df = np.bincount(counts.indices, minlength=counts.shape[1])
            idf = np.log1p((n - df + 0.5) / (df + 0.5))
            lengths = np.asarray(counts.sum(axis=1)).ravel()
            avg = lengths.mean()
            if avg <= 0:
                raise ValueError('Empty lexical corpus')
            row_ids = np.repeat(np.arange(n), np.diff(counts.indptr))
            denominator = counts.data + 1.5 * (1 - 0.75 + 0.75 * lengths[row_ids] / avg)
            weights = idf[counts.indices] * counts.data * 2.5 / denominator
            self.matrix = sparse.csr_matrix((weights.astype(np.float32), counts.indices, counts.indptr),
                                            shape=counts.shape)
        else:
            raise ValueError(method)

    def rank(self, texts, k, block_size=128):
        queries = self.vectorizer.transform(texts)
        rankings, scores = [], []
        for start in range(0, len(texts), block_size):
            dense = (queries[start:start + block_size] @ self.matrix.T).toarray()
            idx, val = stable_topk(dense, k)
            rankings.append(idx)
            scores.append(val)
        return np.vstack(rankings), np.vstack(scores)


def query_metrics(ranking, gold):
    if not gold:
        raise ValueError('Cannot silently drop a query with no gold skills')
    if len(set(map(int, ranking))) != len(ranking):
        raise ValueError('Duplicate skill in ranking')
    hit = np.array([int(i) in gold for i in ranking], dtype=np.float64)
    positions = np.flatnonzero(hit)
    ap = float(np.sum(np.arange(1, len(positions) + 1) / (positions + 1)) / len(gold))
    first = positions[0] if len(positions) else len(ranking)
    depth = min(10, len(ranking))
    discounts = 1 / np.log2(np.arange(depth) + 2)
    dcg = float(hit[:depth] @ discounts)
    ideal = float(discounts[:min(len(gold), depth)].sum())
    return {'MAP': ap, 'MRR@10': float(1 / (first + 1)) if first < 10 else 0.0,
            'R@1': float(hit[:1].sum() / len(gold)), 'R@10': float(hit[:10].sum() / len(gold)),
            'R@50': float(hit[:50].sum() / len(gold)), 'nDCG@10': dcg / ideal}


def evaluate(rankings, gold, domains):
    if len(rankings) != len(gold) or len(domains) != len(gold) or not len(gold):
        raise ValueError('Metric inputs are empty or misaligned')
    rows = [query_metrics(r, g) for r, g in zip(rankings, gold)]
    def average(indices):
        return {metric: float(np.mean([rows[i][metric] for i in indices])) for metric in METRICS}
    overall = average(range(len(rows)))
    overall['Avg'] = float(np.mean([overall[m] for m in METRICS]))
    grouped = {domain: average([i for i, d in enumerate(domains) if d == domain])
               for domain in sorted(set(domains))}
    overall['domain_balanced_R@10'] = float(np.mean([v['R@10'] for v in grouped.values()]))
    return {'overall': overall, 'domains': grouped, 'n_queries': len(rows), 'metric_scale': 'fraction',
            'map_depth': int(rankings.shape[1]), 'relevance': 'binary positive qrels'}, rows


def bootstrap_difference(a, b, count=10000, seed=42):
    delta = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if delta.ndim != 1 or not len(delta) or count < 1:
        raise ValueError('Invalid paired bootstrap inputs')
    rng = np.random.RandomState(seed)
    means = np.empty(count)
    for start in range(0, count, 64):
        size = min(64, count - start)
        indices = rng.randint(0, len(delta), size=(size, len(delta)))
        means[start:start + size] = delta[indices].mean(axis=1)
    return {'mean_difference': float(delta.mean()), 'ci95': np.quantile(means, [0.025, 0.975]).tolist(),
            'resamples': count, 'seed': seed, 'paired_queries': len(delta)}


# ========================================================================
# Local-only model encoding and multi-GPU workers
# ========================================================================

def selected_devices(count, ids=None):
    if count < 0:
        raise ValueError('--num-gpus must be nonnegative (0 explicitly selects CPU)')
    selected = tuple(int(s) for s in ids.split(',')) if ids else tuple(range(count))
    if len(selected) != count or len(set(selected)) != count or any(s < 0 for s in selected):
        raise ValueError('--gpu-ids must contain exactly --num-gpus distinct nonnegative visible ordinals')
    if count:
        import torch
        visible = torch.cuda.device_count()
        if not torch.cuda.is_available() or any(i >= visible for i in selected):
            raise ValueError(f'Requested CUDA ordinals {selected}, but only {visible} devices are visible')
    return selected


def model_fingerprint(path):
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f'Local model directory does not exist: {path}; automatic downloads are disabled')
    files = []
    for item in sorted(path.rglob('*')):
        if item.is_file() and '.cache' not in item.relative_to(path).parts:
            files.append({'path': item.relative_to(path).as_posix(), 'bytes': item.stat().st_size,
                          'sha256': file_hash(item)})
    if not any(f['path'].endswith(('safetensors', 'pytorch_model.bin')) for f in files):
        raise ValueError('Model directory contains no complete model weight files')
    return {'model_hash': digest(files), 'files': files}


def inspect_embedding_source(source, dataset):
    """Verify an existing SRA embedding run and its row order without re-encoding."""
    root = Path(source).expanduser().resolve()
    required = [root / 'encoding.json', root / 'embeddings.npz', root / 'data.json',
                root / 'model_manifest.json', root / 'normalized' / 'skills.jsonl',
                root / 'normalized' / 'queries.jsonl']
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError(f'Embedding source is incomplete: {missing}')
    receipt_path, arrays_path = required[0], required[1]
    receipt = read_json(receipt_path)
    contract = receipt.get('contract', {})
    expected = {
        'model_hash': str,
        'data_hash': str,
        'dimension': int,
        'normalization': str,
        'skill_max_length': int,
        'query_max_length': int,
    }
    for key, kind in expected.items():
        if not isinstance(contract.get(key), kind):
            raise ValueError(f'Embedding source has invalid contract field: {key}')
    if contract['data_hash'] != dataset.fingerprint:
        raise ValueError('Existing embeddings were created from different benchmark data')
    if contract['dimension'] != 1024 or contract['normalization'] != 'L2':
        raise ValueError('Existing embeddings must be 1024-dimensional and L2-normalized')
    if contract['skill_max_length'] <= 0 or contract['query_max_length'] <= 0:
        raise ValueError('Embedding source has invalid token length settings')
    prompt = receipt.get('actual_query_prompt')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('Embedding source is missing its actual query prompt')
    if file_hash(arrays_path) != receipt.get('embeddings_sha256'):
        raise ValueError('Embedding source checksum mismatch')
    model_manifest = read_json(required[3])
    if model_manifest.get('model_hash') != contract['model_hash']:
        raise ValueError('Embedding source model manifest does not match its encoding contract')
    source_data = read_json(required[2])
    if source_data.get('data_hash') != dataset.fingerprint:
        raise ValueError('Embedding source data manifest does not match the current benchmark')

    def check_rows(path, expected_rows, id_key):
        rows = iter(read_jsonl(path))
        for index, expected_row in enumerate(expected_rows):
            try:
                row = next(rows)
            except StopIteration as exc:
                raise ValueError(f'Embedding source row order is incomplete: {path}') from exc
            if (str(row.get(id_key)) != str(expected_row[id_key]) or
                    row.get('text') != expected_row['text']):
                raise ValueError(f'Embedding source row order/content mismatch at {path}:{index + 1}')
        try:
            next(rows)
        except StopIteration:
            return
        raise ValueError(f'Embedding source has extra rows: {path}')

    check_rows(root / 'normalized' / 'skills.jsonl', dataset.skills, 'skill_id')
    check_rows(root / 'normalized' / 'queries.jsonl', dataset.queries, 'query_id')
    return {
        'source_run_dir': str(root),
        'embeddings_sha256': receipt['embeddings_sha256'],
        'encoding_receipt_sha256': file_hash(receipt_path),
        'model_manifest_sha256': file_hash(required[3]),
        'contract': contract,
        'actual_query_prompt': prompt,
    }


def load_reused_embeddings(source, dataset, expected_manifest):
    """Load only verified cached vectors; this path never calls an encoder."""
    actual_manifest = inspect_embedding_source(source, dataset)
    if actual_manifest != expected_manifest:
        raise ValueError('Embedding source changed after run configuration was prepared')
    arrays_path = Path(actual_manifest['source_run_dir']) / 'embeddings.npz'
    with np.load(arrays_path, allow_pickle=False) as arrays:
        if 'skills' not in arrays or 'queries' not in arrays:
            raise ValueError('Embedding cache must contain skills and queries arrays')
        skills = np.asarray(arrays['skills'], dtype=np.float32)
        queries = np.asarray(arrays['queries'], dtype=np.float32)
    if skills.shape != (len(dataset.skills), 1024):
        raise ValueError(f'Cached skill embedding shape mismatch: {skills.shape}')
    if queries.shape != (len(dataset.queries), 1024):
        raise ValueError(f'Cached query embedding shape mismatch: {queries.shape}')
    for name, vectors in [('skills', skills), ('queries', queries)]:
        norms = np.linalg.norm(vectors, axis=1)
        if (not np.isfinite(vectors).all() or np.any(norms < 1e-12) or
                not np.allclose(norms, 1.0, atol=5e-3, rtol=0)):
            raise ValueError(f'Cached {name} embeddings are non-finite or not L2-normalized')
    return normalize(skills), normalize(queries)


# ========================================================================
# Run configuration helpers
# ========================================================================

def integers(value):
    try:
        result = [int(s) for s in value.split(',')]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected comma-separated integers') from exc
    if not result or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError('Integer list must be nonempty and unique')
    return result


def initialize(root, config, resume, allow_runner_code_mismatch=False):
    root = Path(root)
    if resume:
        if not (root / 'config.json').is_file():
            raise ValueError('--resume requires an initialized run with config.json')
        existing = read_json(root / 'config.json')
        recorded_config = existing['scientific_config']
        if recorded_config != config:
            keys = sorted(k for k in set(recorded_config) | set(config)
                          if recorded_config.get(k) != config.get(k))
            hash_fields = {'runner_code_hash', 'code_hash'}
            if not (allow_runner_code_mismatch and len(keys) == 1 and keys[0] in hash_fields):
                raise ValueError(f'Resume configuration/source/code mismatch: {keys}; create a new run')
            lock_path = root / '.running.lock'
            if lock_path.exists():
                raise RuntimeError(f'Cannot accept code hash mismatch while run is locked: {lock_path}')
            hash_field = keys[0]
            write_json(root / 'runner_code_compatibility.json', {
                'hash_field': hash_field,
                'recorded_code_hash': recorded_config[hash_field],
                'active_code_hash': config[hash_field],
                'canonical_config_hash': existing['config_hash'],
                'accepted_mismatch_keys': keys,
                'created_utc': now(),
                'note': 'Explicit resume override; recorded config, artifact and task identities remain canonical.'})
            log(f'WARNING: accepting explicit code-hash-only resume override for {hash_field}; keeping the recorded configuration for existing identities')
        return recorded_config
    if root.exists() and any(root.iterdir()):
        raise ValueError(f'Refusing to overwrite nonempty run directory: {root}; use a new path or --resume')
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / 'config.json', {'created_utc': now(), 'config_hash': digest(config),
                                      'scientific_config': config})
    return config


# ========================================================================
# Independent fixed K6/R2 agent index
# ========================================================================

def agent_projection(skills, calibration):
    """Paper's fixed seed-42, K=6/R=2 regional residual projection; no gold labels."""
    from sklearn.cluster import KMeans
    skills, calibration = normalize(skills), normalize(calibration)
    mean = skills.astype(np.float64).mean(axis=0)
    centered_cal = calibration.astype(np.float64) - mean
    centered_skills = skills.astype(np.float64) - mean
    km = KMeans(n_clusters=6, random_state=42, n_init=10, algorithm='lloyd',
                max_iter=300, tol=1e-4).fit(normalize(centered_cal))
    anchors, _ = dense_rank(centered_cal, centered_skills, 1)
    residual = centered_cal - centered_skills[anchors[:, 0]]
    columns, regions = [], []
    for cluster in range(6):
        x = residual[km.labels_ == cluster]
        used = len(x) >= 3
        values = np.empty(0)
        if used:
            values, vectors = np.linalg.eigh(x.T @ x / len(x))
            order = np.argsort(values)[::-1][:2]
            values = values[order]
            columns.append(vectors[:, order])
        regions.append({'cluster': cluster, 'n_calibration': len(x), 'used': used,
                        'eigenvalues': values.tolist()})
    if not columns:
        raise ValueError('No region has R+1 calibration queries')
    vectors = np.hstack(columns)
    u, singular, _ = np.linalg.svd(vectors, full_matrices=False)
    tolerance = max(1e-7, np.finfo(np.float32).eps * max(vectors.shape) * singular[0])
    basis = u[:, singular > tolerance]
    if basis.shape[1] >= skills.shape[1]:
        raise ValueError('Union projection would remove the entire embedding space')
    transformed = normalize(centered_skills - (centered_skills @ basis) @ basis.T)
    return {'mean': mean, 'basis': basis, 'cluster_centers': km.cluster_centers_,
            'transformed_skills': transformed}, {'regions': regions, 'union_rank': basis.shape[1],
            'residual_moment': 'uncentered', 'svd_tolerance': float(tolerance)}


def prepare_agent_retrieval(args, data, run_root):
    """Fit the fixed K6/R2 agent index from this split and verified cached vectors."""
    from threadpoolctl import threadpool_limits
    root = Path(run_root) / 'retrieval'
    cal, _, split = make_split(data, args.calibration_ratio, args.split_seed)
    source_manifest = args.embedding_source_manifest
    if not isinstance(source_manifest, dict):
        raise ValueError('Run config is missing its verified embedding source manifest')
    protocol = {'experiment': 'sra_agent_local_projection_cached_embeddings',
                'data_hash': data.fingerprint, 'split_hash': split['split_hash'],
                'code_hash': code_hash(), 'k': 6, 'rank': 2, 'fit_seed': 42,
                'embedding_source': source_manifest, 'dimension': 1024}
    if args.stage == 'evaluate' and not (root / 'agent_artifact.json').is_file():
        raise ValueError("Rescoring requires this run's completed retrieval artifact")
    protocol = initialize(root, protocol, resume=(root / 'config.json').is_file(),
                          allow_runner_code_mismatch=args.resume_allow_runner_code_mismatch)
    if not (root / 'data.json').exists():
        save_normalized(data, root, split)
    elif read_json(root / 'split.json') != split:
        raise ValueError('Stored agent split manifest changed')
    reused_path = root / 'reused_embeddings.json'
    if reused_path.exists() and read_json(reused_path) != source_manifest:
        raise ValueError('Stored embedding source manifest changed')
    write_json(reused_path, source_manifest)
    skills, queries = load_reused_embeddings(args.embedding_run_dir, data, source_manifest)
    numeric = {k: v for k, v in environment()['packages'].items()
               if k in {'numpy', 'scipy', 'scikit-learn'}}
    contract = {'protocol_hash': digest(protocol), 'embedding_source': source_manifest,
                'numeric_packages': numeric}
    receipt_path = root / 'agent_artifact.json'
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt['contract'] != contract:
            if args.stage != 'evaluate' or any(receipt['contract'].get(k) != contract[k]
                                              for k in ['protocol_hash', 'embedding_source']):
                raise ValueError('Agent projection fitting contract changed; create a new run')
        if file_hash(root / 'agent_artifact.npz') != receipt['sha256']:
            raise ValueError('Agent artifact checksum mismatch')
    else:
        with threadpool_limits(limits=args.cpu_threads):
            arrays, diagnostics = agent_projection(skills, queries[cal])
        metadata = {'method': 'skillcrop', 'config': {'k': 6, 'rank': 2},
                    'data_hash': data.fingerprint, 'split_hash': split['split_hash'],
                    'embedding_source_sha256': source_manifest['embeddings_sha256'],
                    'purpose': 'independent_agent_fixed_K6_R2', **diagnostics}
        save_npz(root / 'agent_artifact.npz', metadata_json=np.array(json.dumps(metadata)), **arrays)
        receipt = {'sha256': file_hash(root / 'agent_artifact.npz'), 'contract': contract,
                   'data_hash': data.fingerprint, 'config': {'k': 6, 'rank': 2}}
        write_json(receipt_path, receipt)
    with np.load(root / 'agent_artifact.npz', allow_pickle=False) as stored:
        metadata = json.loads(str(stored['metadata_json']))
        if (metadata['config'] != {'k': 6, 'rank': 2} or metadata['data_hash'] != data.fingerprint
                or metadata.get('embedding_source_sha256') != source_manifest['embeddings_sha256']
                or stored['transformed_skills'].shape != (len(data.skills), 1024)):
            raise ValueError('Invalid fixed agent artifact configuration/data/source/shape')
    return {'artifact_sha256': receipt['sha256'], 'encoding_contract': source_manifest['contract'],
            'embedding_source': source_manifest, 'split_hash': split['split_hash']}


TOOLQA_TEXT_CORPORA = [
    ('agenda', 'agenda/agenda_descriptions_merged.jsonl', 'event'),
    ('scirex', 'scirex/Preprocessed_Scirex.jsonl', 'content'),
]


def prepare_toolqa_embedding_cache(args, model_manifest):
    """Encode official ToolQA text indexes once, outside per-tool timeouts."""
    cache_root = Path(args.toolqa_embedding_cache_dir).expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    encoder = None
    entries = {}

    def validate_arrays(cache_path, identity):
        with np.load(cache_path, allow_pickle=False) as stored:
            if not {'metadata_json', 'texts', 'embeddings'}.issubset(stored.files):
                raise ValueError(f'Incomplete ToolQA embedding cache: {cache_path}')
            metadata = json.loads(str(stored['metadata_json']))
            texts = stored['texts'].astype(str).tolist()
            vectors = np.asarray(stored['embeddings'], dtype=np.float32)
        if metadata.get('identity') != identity:
            raise ValueError(f'ToolQA embedding cache contract mismatch: {cache_path}')
        if (vectors.ndim != 2 or vectors.shape[0] != len(texts) or
                len(texts) != metadata.get('rows') or vectors.shape[1] != metadata.get('dimension')):
            raise ValueError(f'ToolQA embedding cache shape mismatch: {cache_path}')
        norms = np.linalg.norm(vectors, axis=1)
        if (not np.isfinite(vectors).all() or np.any(norms < 1e-12) or
                not np.allclose(norms, 1.0, atol=5e-3, rtol=0)):
            raise ValueError(f'ToolQA embedding cache contains invalid or unnormalized vectors: {cache_path}')
        return metadata

    for name, relative_path, text_field in TOOLQA_TEXT_CORPORA:
        corpus_path = (Path(args.toolqa_data_dir) / relative_path).resolve()
        if not corpus_path.is_file():
            raise ValueError(f'Missing ToolQA text corpus: {corpus_path}')
        identity = {
            'name': name,
            'corpus_relative_path': relative_path,
            'corpus_sha256': file_hash(corpus_path),
            'text_field': text_field,
            'model_hash': model_manifest['model_hash'],
            'encoder': 'SentenceTransformer.encode default settings; row-wise L2 normalization',
        }
        cache_key = digest(identity)
        cache_path = cache_root / f'{name}-{cache_key[:20]}.npz'
        receipt_path = cache_path.with_suffix('.json')
        if receipt_path.exists() and not cache_path.is_file():
            raise ValueError(f'ToolQA cache receipt exists but its vector file is missing: {cache_path}')

        if cache_path.is_file():
            metadata = validate_arrays(cache_path, identity)
            cache_sha256 = file_hash(cache_path)
            if receipt_path.is_file():
                receipt = read_json(receipt_path)
                if (receipt.get('identity') != identity or receipt.get('metadata') != metadata or
                        receipt.get('cache_sha256') != cache_sha256):
                    raise ValueError(f'ToolQA cache receipt/checksum mismatch: {receipt_path}')
            else:
                write_json(receipt_path, {'identity': identity, 'metadata': metadata,
                                          'cache_sha256': cache_sha256})
            log(f'ToolQA {name}: using verified cached index ({metadata["rows"]} documents)')
        else:
            documents = []
            for row in read_jsonl(corpus_path):
                value = row.get(text_field)
                if not isinstance(value, str):
                    raise ValueError(f'ToolQA {relative_path} field {text_field!r} must contain strings')
                documents.append(value)
            if not documents:
                raise ValueError(f'ToolQA text corpus is empty: {corpus_path}')
            if encoder is None:
                from sentence_transformers import SentenceTransformer
                log(f'Loading ToolQA encoder on CPU from {args.tool_embedding_model_path}')
                encoder = SentenceTransformer(str(Path(args.tool_embedding_model_path).resolve()), device='cpu')
            log(f'ToolQA {name}: encoding {len(documents)} documents once on CPU')
            vectors = np.asarray(encoder.encode(documents, show_progress_bar=True), dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[0] != len(documents) or not np.isfinite(vectors).all():
                raise ValueError(f'ToolQA encoder returned invalid vectors for {relative_path}: {vectors.shape}')
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            vectors = vectors / norms
            metadata = {'identity': identity, 'rows': len(documents),
                        'dimension': int(vectors.shape[1]), 'normalization': 'L2'}
            save_npz(cache_path, metadata_json=np.array(json.dumps(metadata, ensure_ascii=False)),
                     texts=np.asarray(documents, dtype=np.str_), embeddings=vectors)
            cache_sha256 = file_hash(cache_path)
            write_json(receipt_path, {'identity': identity, 'metadata': metadata,
                                      'cache_sha256': cache_sha256})
            log(f'ToolQA {name}: cached {len(documents)} normalized vectors at {cache_path}')

        entries[name] = {
            'corpus_path': str(corpus_path),
            'corpus_sha256': identity['corpus_sha256'],
            'text_field': text_field,
            'cache_path': str(cache_path.resolve()),
            'cache_sha256': cache_sha256,
            'metadata': metadata,
        }

    return {'schema_version': 1, 'cache_dir': str(cache_root),
            'model_hash': model_manifest['model_hash'], 'corpora': entries}


# ========================================================================
# Official engine integration, tools and request metering
# ========================================================================

class InputBudgetExceeded(ValueError):
    pass


class MeasuredClient:
    """Wrap the SDK transport, including LLM Selection's provider request."""
    def __init__(self, inner, tokenizer, settings):
        self.inner, self.tokenizer, self.settings = inner, tokenizer, settings
        self.chat = SimpleNamespace(completions=self)

    def begin(self, task, directory):
        self.task, self.directory = task, Path(directory)
        self.stage = 'selection'
        self.records, self.stage_counts = [], {}

    def create(self, **kwargs):
        stage_index = self.stage_counts.get(self.stage, 0)
        self.stage_counts[self.stage] = stage_index + 1
        seed = int(digest([self.task['repeat_seed'], self.task['instance']['dataset'],
                           self.task['instance']['instance_id'], self.stage, stage_index])[:8], 16) % (2**31)
        kwargs['seed'], kwargs['top_p'] = seed, 1.0
        if self.stage == 'inference':
            kwargs['temperature'] = self.settings['temperature']
            kwargs['max_tokens'] = self.settings['max_tokens']
        extra = kwargs.get('extra_body') or {}
        template_kwargs = extra.get('chat_template_kwargs', {})
        tokens = self.tokenizer.apply_chat_template(kwargs['messages'], tokenize=True,
                                                    add_generation_prompt=True, **template_kwargs)
        record = {'stage': self.stage, 'step': stage_index, 'seed': seed, 'started_utc': now(),
                  'request': copy.deepcopy(kwargs), 'prompt_hash': digest(kwargs['messages']),
                  'input_tokens_before_generation': len(tokens)}
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / 'calls-started.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')
        start = time.perf_counter()
        try:
            if len(tokens) + kwargs['max_tokens'] > self.settings['context_length']:
                raise InputBudgetExceeded('Prompt + output budget exceeds context cap; implicit truncation is disabled')
            response = self.inner.chat.completions.create(**kwargs)
            record['response'] = response.model_dump(mode='json')
            record['usage'] = response.usage.model_dump(mode='json') if response.usage is not None else None
            return response
        except Exception as exc:
            record['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            record['seconds'] = time.perf_counter() - start
            self.records.append(record)
            self.directory.mkdir(parents=True, exist_ok=True)
            with (self.directory / 'calls.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')

    def usage(self):
        complete = all(r.get('usage') is not None for r in self.records if 'response' in r)
        usages = [r['usage'] for r in self.records if r.get('usage')]
        return {'input_tokens': sum(u['prompt_tokens'] for u in usages),
                'output_tokens': sum(u['completion_tokens'] for u in usages),
                'total_tokens': sum(u['total_tokens'] for u in usages),
                'usage_complete': complete and bool(usages), 'calls': len(self.records),
                'selection_seconds': sum(r['seconds'] for r in self.records if r['stage'] == 'selection'),
                'llm_seconds': sum(r['seconds'] for r in self.records)}


def install_tools_meter(settings, state):
    from sragents.toolqa.tools import ToolEnvironment
    from sragents.infer.engines import progressive_disclosure, tool_loop

    def timed(function):
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            record = {'function': function.__qualname__, 'arguments': repr(args[1:] if args and
                       isinstance(args[0], ToolEnvironment) else args), 'kwargs': repr(kwargs), 'started_utc': now()}
            def alarm(signum, frame):
                raise TimeoutError('Per-tool time budget exceeded')
            previous = signal.signal(signal.SIGALRM, alarm)
            signal.setitimer(signal.ITIMER_REAL, settings['tool_timeout'])
            try:
                result = function(*args, **kwargs)
                record['output'] = str(result)
                return result
            except Exception as exc:
                record['error'] = f'{type(exc).__name__}: {exc}'
                raise
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous)
                record['seconds'] = time.perf_counter() - start
                if state.get('directory'):
                    with (state['directory'] / 'tools.jsonl').open('a', encoding='utf-8') as f:
                        f.write(json.dumps(record, ensure_ascii=False) + '\n')
                    state['tool_seconds'] += record['seconds']
        return wrapper
    ToolEnvironment.execute = timed(ToolEnvironment.execute)
    original = tool_loop.execute_tool
    tool_loop.execute_tool = timed(original)
    progressive_disclosure.execute_tool = timed(original)


class WorkerRuntime:
    def __init__(self, settings, endpoint, model, method):
        self.settings, self.endpoint, self.model, self.method = settings, endpoint, model, method
        source = Path(settings['official_root']) / 'src'
        sys.path.insert(0, str(source))
        from sragents import corpus as corpus_module
        self.corpus = {s['skill_id']: s for s in read_json(settings['corpus_path'])}
        corpus_module._cache = self.corpus
        self.engines = {}
        self.state = {}
        if settings['stage'] != 'evaluate':
            from openai import OpenAI
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(settings['model_path'], local_files_only=True, trust_remote_code=False)
            inner = OpenAI(base_url=endpoint, api_key='local', max_retries=0, timeout=settings['request_timeout'])
            self.client = MeasuredClient(inner, tokenizer, settings)
            if method in {'llm_selection', 'progressive_disclosure'}:
                from sragents.corpus import skill_text
                from sragents.retrieve.bm25 import BM25Retriever
                self.bm25 = BM25Retriever(k1=1.5, b=0.75)
                ordered = list(self.corpus.values())
                self.bm25.build_index([s['skill_id'] for s in ordered], [skill_text(s) for s in ordered])
            if method == 'skillcrop':
                retrieval_root = Path(settings['retrieval_dir'])
                embedding_root = Path(settings['embedding_run_dir'])
                query_rows = list(read_jsonl(retrieval_root / 'normalized' / 'queries.jsonl'))
                query_ids = [str(row['query_id']) for row in query_rows]
                if len(query_ids) != len(set(query_ids)):
                    raise ValueError('Duplicate query IDs in cached embedding order')
                self.query_id_to_index = {query_id: index for index, query_id in enumerate(query_ids)}
                with np.load(embedding_root / 'embeddings.npz', allow_pickle=False) as cached:
                    self.query_embeddings = np.asarray(cached['queries'], dtype=np.float32)
                if self.query_embeddings.shape != (len(query_ids), 1024):
                    raise ValueError('Cached query vectors do not match the run query-ID index')
                with np.load(retrieval_root / 'agent_artifact.npz', allow_pickle=False) as a:
                    self.mean, self.basis, self.index = a['mean'], a['basis'], a['transformed_skills']
                self.skill_ids = [s['skill_id'] for s in sorted(self.corpus.values(), key=lambda x: x['skill_id'])]
            if settings.get('toolqa_embedding_cache_manifest'):
                import threading
                from sragents.toolqa.tools import text
                cache_entries = settings['toolqa_embedding_cache_manifest']['corpora']
                cache_by_key = {(entry['corpus_path'], entry['text_field']): entry
                                for entry in cache_entries.values()}
                text.get_shared_retriever = partial(text.get_shared_retriever,
                                                    model_name=settings['tool_embedding_model_path'])
                encoder_holder = {}
                encoder_lock = threading.Lock()

                def shared_toolqa_encoder(model_name):
                    if 'model' not in encoder_holder:
                        with encoder_lock:
                            if 'model' not in encoder_holder:
                                from sentence_transformers import SentenceTransformer
                                encoder_holder['model'] = SentenceTransformer(model_name, device='cpu')
                    return encoder_holder['model']

                def load_cached_toolqa_index(retriever):
                    if retriever._embeddings is not None:
                        return
                    with retriever._init_lock:
                        if retriever._embeddings is not None:
                            return
                        key = (str(retriever.corpus_path.resolve()), retriever.text_field)
                        entry = cache_by_key.get(key)
                        if entry is None:
                            raise ValueError(f'No precomputed ToolQA index for corpus/field {key}')
                        cache_path = Path(entry['cache_path'])
                        if not cache_path.is_file() or file_hash(cache_path) != entry['cache_sha256']:
                            raise ValueError(f'ToolQA vector cache is missing or changed: {cache_path}')
                        if file_hash(retriever.corpus_path) != entry['corpus_sha256']:
                            raise ValueError(f'ToolQA source corpus changed: {retriever.corpus_path}')
                        with np.load(cache_path, allow_pickle=False) as stored:
                            metadata = json.loads(str(stored['metadata_json']))
                            if metadata != entry['metadata']:
                                raise ValueError(f'ToolQA cached metadata mismatch: {cache_path}')
                            texts = stored['texts'].astype(str).tolist()
                            vectors = np.asarray(stored['embeddings'], dtype=np.float32)
                        if (vectors.ndim != 2 or vectors.shape[0] != len(texts) or
                                len(texts) != metadata['rows'] or vectors.shape[1] != metadata['dimension']):
                            raise ValueError(f'ToolQA cached index shape mismatch: {cache_path}')
                        norms = np.linalg.norm(vectors, axis=1)
                        if (not np.isfinite(vectors).all() or np.any(norms < 1e-12) or
                                not np.allclose(norms, 1.0, atol=5e-3, rtol=0)):
                            raise ValueError(f'ToolQA cached index is not finite and L2-normalized: {cache_path}')
                        retriever._texts = texts
                        retriever._embeddings = vectors
                        retriever._model = shared_toolqa_encoder(retriever.model_name)

                text.TextRetriever._ensure_index = load_cached_toolqa_index
            install_tools_meter(settings, self.state)
        # Import all official evaluator modules before declaring the worker ready.
        from sragents.evaluate import evaluate
        self.evaluate = evaluate

    def provide(self, task):
        instance, method = task['instance'], self.method
        candidates = []
        if method == 'llm_direct':
            return [], []
        if method == 'oracle':
            candidates = list(instance['skill_annotations'])
        elif method in {'llm_selection', 'progressive_disclosure'}:
            from sragents.cli.retrieve import _build_query
            candidates = [sid for sid, score in self.bm25.retrieve([_build_query(instance)], top_k=50)[0]]
            if method == 'llm_selection':
                from sragents.infer.providers.llm_select import LLMSelectProvider
                from sragents.llm import get_extra_body
                # Reuse official selection implementation while sharing our metered client/corpus.
                provider = object.__new__(LLMSelectProvider)
                provider._pool, provider._model, provider._client = 50, self.model, self.client
                provider._extra_body = get_extra_body(self.model, thinking=False)
                provider._max_retries, provider._corpus = 3, self.corpus
                provider._lookup = {instance['instance_id']: [{'skill_id': s} for s in candidates]}
                return provider.provide(instance), candidates
        elif method == 'skillcrop':
            query_id = str(instance['instance_id'])
            if query_id not in self.query_id_to_index:
                raise ValueError(f'No cached embedding for query ID {query_id}')
            vector = self.query_embeddings[self.query_id_to_index[query_id]][None, :]
            centered = vector.astype(np.float64) - self.mean
            projected = normalize(centered - (centered @ self.basis) @ self.basis.T)
            rankings, _ = dense_rank(projected, self.index, 3, block_size=1)
            candidates = [self.skill_ids[i] for i in rankings[0]]
        else:
            raise ValueError(method)
        if any(s not in self.corpus for s in candidates):
            raise ValueError('Provider returned an unknown skill')
        return [self.corpus[s] for s in candidates], candidates

    def engine(self, domain):
        key = domain == 'toolqa'
        if key not in self.engines:
            from sragents.infer import get_engine
            pd = self.method == 'progressive_disclosure'
            name = ('react_progressive_disclosure' if pd else 'react') if key else ('progressive_disclosure' if pd else 'direct')
            kwargs = {'max_tokens': self.settings['max_tokens'], 'thinking': False}
            if key:
                kwargs.update(max_steps=self.settings['max_steps'], toolqa_data_dir=self.settings['toolqa_data_dir'])
            else:
                kwargs['temperature'] = self.settings['temperature']
                if pd:
                    kwargs['max_rounds'] = self.settings['max_steps']
            self.engines[key] = get_engine(name, **kwargs)
        return self.engines[key]

    def task(self, task):
        directory = Path(self.settings['run_dir']) / task['record_dir']
        directory.mkdir(parents=True, exist_ok=True)
        attempt_dir = directory / f'attempt-{task["attempt"]}'
        attempt_dir.mkdir(parents=True, exist_ok=True)
        inference_path = directory / 'inference.json'
        self.state.update(directory=attempt_dir, tool_seconds=0.0)
        try:
            if inference_path.exists():
                inference = read_json(inference_path)
                if inference['task_key'] != task['task_key'] or inference['config_hash'] != self.settings['config_hash']:
                    raise ValueError('Inference cache identity mismatch')
            elif self.settings['stage'] == 'evaluate':
                return {'status': 'missing_inference', 'correct': False, 'retryable': False}
            else:
                self.client.begin(task, attempt_dir)
                started = time.perf_counter()
                skills, candidates = self.provide(task)
                access_seconds = time.perf_counter() - started
                self.client.stage = 'inference'
                result = self.engine(task['instance']['dataset']).run(task['instance'], skills, self.client,
                                                                     self.model, corpus=self.corpus)
                latency = time.perf_counter() - started
                inference = {'task_key': task['task_key'], 'config_hash': self.settings['config_hash'],
                             'profile_id': self.settings['profile_id'],
                             'raw_output': result.raw_output, 'transcript': result.transcript,
                             'candidate_ids': candidates, 'skill_ids_used': result.skill_ids_used,
                             'engine_meta': result.meta, 'usage': self.client.usage(), 'latency_seconds': latency,
                             'skill_access_seconds': access_seconds, 'tool_seconds': self.state['tool_seconds'],
                             'completed_utc': now(), 'attempt': task['attempt']}
                write_json(inference_path, inference)
            start_eval = time.perf_counter()
            evaluation = self.evaluate(inference['raw_output'], task['instance'])
            write_json(attempt_dir / 'evaluation.json', evaluation)
            return {'status': 'completed', 'correct': bool(evaluation['correct']), 'retryable': False,
                    'latency_seconds': inference['latency_seconds'], 'usage': inference['usage'],
                    'evaluation_seconds': time.perf_counter() - start_eval, 'evaluation': evaluation,
                    'inference_attempt': inference['attempt']}
        except Exception as exc:
            is_eval = inference_path.exists()
            retryable = type(exc).__name__ in {'APIConnectionError', 'APITimeoutError', 'InternalServerError', 'RateLimitError'}
            error = {'status': 'evaluation_error' if is_eval else 'inference_error', 'correct': False,
                     'error': f'{type(exc).__name__}: {exc}', 'retryable': retryable,
                     'traceback': traceback.format_exc()}
            if not is_eval and hasattr(self, 'client') and hasattr(self.client, 'records'):
                error['usage'] = self.client.usage()
            write_json(attempt_dir / 'error.json', error)
            return error


def worker_loop(connection, settings, endpoint, model, method):
    os.setsid()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Keep tool/query encoders off the LLM-serving GPUs.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['VLLM_NO_USAGE_STATS'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['OMP_NUM_THREADS'] = str(settings['worker_cpu_threads'])
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=settings['worker_cpu_threads']):
            runtime = WorkerRuntime(settings, endpoint, model, method)
            connection.send({'ready': True})
            while True:
                task = connection.recv()
                if task is None:
                    break
                connection.send(runtime.task(task))
    except EOFError:
        pass
    except Exception:
        connection.send({'fatal': traceback.format_exc()})
    finally:
        connection.close()


# ========================================================================
# Agent experiment scheduling and reporting
# ========================================================================

METHODS = ['llm_direct', 'oracle', 'llm_selection', 'progressive_disclosure', 'skillcrop']


MODEL_NAMES = {'qwen': 'Qwen3-4B', 'llama': 'Llama-3.1-8B-Instruct'}


def parser():
    p = argparse.ArgumentParser(description='SRA-Bench end-to-end: official engines, local models, multi-GPU replicas')
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=BUNDLE / 'sra-bench')
    p.add_argument('--official-root', type=Path, default=BUNDLE / 'external' / 'SR-Agents')
    p.add_argument('--toolqa-data-dir', type=Path,
                   default=BUNDLE / 'external' / 'SR-Agents' / 'data' / 'external' / 'toolqa' / 'external_corpus')
    p.add_argument('--qwen-model-path', type=Path)
    p.add_argument('--llama-model-path', type=Path)
    p.add_argument('--embedding-run-dir', type=Path,
                   help='Existing verified run containing embeddings.npz and encoding.json; no re-encoding is performed')
    p.add_argument('--calibration-ratio', type=float, default=0.1,
                   help='Held-out calibration fraction; default 0.1 gives a 1:9 calibration/test split')
    p.add_argument('--split-seed', type=int, default=42)
    p.add_argument('--tool-embedding-model-path', type=Path, help='Local ToolQA text-retrieval encoder; used only with explicit runtime-embedding opt-in')
    p.add_argument('--toolqa-embedding-cache-dir', type=Path, help='Verified ToolQA corpus-index cache; defaults to RUN_DIR/toolqa_embedding_cache')
    p.add_argument('--allow-toolqa-runtime-embedding', action='store_true',
                   help='Explicitly allow official ToolQA tools to encode their separate corpus and live queries on CPU')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--fresh', action='store_true')
    mode.add_argument('--resume', action='store_true')
    p.add_argument('--resume-allow-runner-code-mismatch', action='store_true',
                   help='Allow resume only when runner_code_hash or nested retrieval code_hash is the sole difference; preserve recorded identities')
    p.add_argument('--retry-failed', action='store_true', help='Explicitly revisit terminal infrastructure/evaluation failures; never wrong answers')
    p.add_argument('--stage', choices=['all', 'prepare', 'run', 'evaluate'], default='all')
    p.add_argument('--models', nargs='+', choices=MODEL_NAMES, default=list(MODEL_NAMES))
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    p.add_argument('--domains', nargs='+', choices=SRA_DOMAINS, default=list(SRA_DOMAINS))
    p.add_argument('--repeat-seeds', type=integers, default=[42])
    p.add_argument('--num-gpus', type=int, default=1)
    p.add_argument('--gpu-ids')
    p.add_argument('--tp-size', type=int, default=1)
    p.add_argument('--workers-per-replica', type=int, default=2)
    p.add_argument('--cpu-threads', type=int, default=16)
    p.add_argument('--temperature', type=float, default=0.7)
    p.add_argument('--max-tokens', type=int, default=4096)
    p.add_argument('--context-length', type=int, default=32768)
    p.add_argument('--max-steps', type=int, default=20)
    p.add_argument('--task-timeout', type=float, default=1800)
    p.add_argument('--tool-timeout', type=float, default=60)
    p.add_argument('--request-timeout', type=float, default=600)
    p.add_argument('--startup-timeout', type=float, default=600)
    p.add_argument('--max-retries', type=int, default=2, help='Additional infrastructure retries; no answer-based retries')
    p.add_argument('--base-port', type=int, default=8100)
    p.add_argument('--gpu-memory-utilization', type=float, default=0.85)
    p.add_argument('--limit-per-domain', type=int, default=0, help='SMOKE ONLY: deterministic first N task IDs per domain')
    return p


def build_tasks(instances, models, methods, seeds, test_ids):
    tasks = []
    seen_ids = set()
    for instance in instances:
        query_id = str(instance['instance_id'])
        if query_id in seen_ids:
            raise ValueError(f'Duplicate instance ID in selected domains: {query_id}')
        seen_ids.add(query_id)
    for model in models:
        for method in methods:
            for seed in seeds:
                for instance in instances:
                    query_id = str(instance['instance_id'])
                    if query_id not in test_ids:
                        continue
                    identity = [model, method, seed, instance['dataset'], instance['instance_id']]
                    key = digest(identity)
                    tasks.append({'task_key': key, 'model': model, 'method': method, 'repeat_seed': seed,
                                  'instance': instance, 'is_calibration_query': False,
                                  'record_dir': f'records/{model}/{method}/seed-{seed}/{instance["dataset"]}/{key[:24]}'})
    return tasks


def stop_group(process):
    if process is None:
        return
    # Only processes launched by this runner with their own session/process group are stopped.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.terminate()
    try:
        process.wait(timeout=5) if isinstance(process, subprocess.Popen) else process.join(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    alive = process.poll() is None if isinstance(process, subprocess.Popen) else process.is_alive()
    if alive:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            process.kill()
        process.wait() if isinstance(process, subprocess.Popen) else process.join()


@contextmanager
def servers(model_path, served_name, devices, args, root):
    from urllib.request import urlopen, Request
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    physical = visible.split(',') if visible else None
    processes, endpoints = [], []
    logs = []
    try:
        for rank, start in enumerate(range(0, len(devices), args.tp_size)):
            group = devices[start:start + args.tp_size]
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = ','.join(physical[i] if physical else str(i) for i in group)
            env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
            port = args.base_port + rank
            with socket.socket() as check:
                check.bind(('127.0.0.1', port))
            command = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server', '--model', str(model_path),
                       '--served-model-name', served_name, '--host', '127.0.0.1', '--port', str(port),
                       '--tensor-parallel-size', str(args.tp_size), '--dtype', 'bfloat16',
                       '--max-model-len', str(args.context_length), '--generation-config', 'vllm',
                       '--gpu-memory-utilization', str(args.gpu_memory_utilization),
                       '--max-num-seqs', str(args.workers_per_replica), '--seed', '42']
            # vLLM renamed this boolean CLI option; inspect its installed parser help.
            help_text = subprocess.check_output([sys.executable, '-m', 'vllm.entrypoints.openai.api_server', '--help'],
                                                env=env, text=True, stderr=subprocess.STDOUT, timeout=120)
            if '--disable-prefix-caching' in help_text:
                command.append('--disable-prefix-caching')
            elif '--no-enable-prefix-caching' in help_text:
                command.append('--no-enable-prefix-caching')
            else:
                raise RuntimeError('Installed vLLM cannot explicitly disable prefix caching; use a supported version')
            path = root / 'server_logs' / f'{served_name}-replica-{rank}.log'
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.open('a', encoding='utf-8')
            logs.append(handle)
            process = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            processes.append(process)
            endpoint = f'http://127.0.0.1:{port}/v1'
            deadline = time.monotonic() + args.startup_timeout
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f'vLLM exited; inspect {path}')
                try:
                    with urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError(f'Model startup timeout; inspect {path}')
                time.sleep(1)
            warmup = {'model': served_name, 'messages': [{'role': 'user', 'content': 'Hello'}],
                      'max_tokens': 1, 'temperature': 0, 'seed': 42}
            if served_name.startswith('Qwen3'):
                warmup['chat_template_kwargs'] = {'enable_thinking': False}
            req = Request(endpoint + '/chat/completions', data=json.dumps(warmup).encode(),
                          headers={'Content-Type': 'application/json'})
            with urlopen(req, timeout=args.request_timeout) as response:
                response.read()
            endpoints.append(endpoint)
            write_json(root / 'server_logs' / f'{served_name}-replica-{rank}.json',
                       {'command': command, 'CUDA_VISIBLE_DEVICES': env['CUDA_VISIBLE_DEVICES'], 'endpoint': endpoint})
        yield endpoints
    finally:
        for process in reversed(processes):
            stop_group(process)
        for handle in logs:
            handle.close()


def task_done(task, settings):
    path = Path(settings['run_dir']) / task['record_dir'] / 'final.json'
    if not path.exists():
        return False
    record = read_json(path)
    if record['config_hash'] != settings['config_hash'] or record['task_key'] != task['task_key']:
        raise ValueError(f'Final task identity changed: {path}')
    for name, expected in record.get('output_hashes', {}).items():
        file = path.parent / name
        if not file.is_file() or file_hash(file) != expected:
            raise ValueError(f'Changed task output: {file}')
    if settings['stage'] == 'evaluate':
        return False  # Verify the original trace before recomputing scores.
    if settings.get('retry_failed') and record['status'] != 'completed':
        return False
    return True


def phase(tasks, settings, endpoints, model, method, args):
    ctx = multiprocessing.get_context('spawn')
    worker_count = len(endpoints) * args.workers_per_replica
    queues = [deque() for _ in range(worker_count)]
    for task in tasks:
        if not task_done(task, settings):
            queues[int(task['task_key'][:8], 16) % worker_count].append(dict(task))
    if not any(queues):
        log(f'Verified completed phase: {model}/{method}')
        return
    slots = [None] * worker_count

    def launch(i):
        parent, child = ctx.Pipe()
        process = ctx.Process(target=worker_loop, args=(child, settings,
                              endpoints[i // args.workers_per_replica], model, method))
        process.start()
        child.close()
        return {'process': process, 'pipe': parent, 'ready': False, 'task': None, 'started': time.monotonic()}

    finished = 0

    def finish(i, slot, response):
        nonlocal finished
        task = slot['task']
        directory = Path(settings['run_dir']) / task['record_dir']
        record = {**response, **{k: task[k] for k in ['task_key', 'model', 'method', 'repeat_seed', 'is_calibration_query', 'attempt']},
                  'instance_id': task['instance']['instance_id'], 'domain': task['instance']['dataset'],
                  'config_hash': settings['config_hash'], 'profile_id': settings['profile_id'], 'completed_utc': now()}
        if (directory / 'inference.json').exists():
            record['profile_id'] = read_json(directory / 'inference.json')['profile_id']
            record['evaluation_profile_id'] = settings['profile_id']
        write_json(directory / f'attempt-{task["attempt"]}' / 'result.json', record)
        retries = task.get('_infra_retries', 0)
        if response.get('retryable') and retries < args.max_retries:
            task['_infra_retries'] = retries + 1
            queues[i].appendleft(task)
        else:
            record['output_hashes'] = {p.relative_to(directory).as_posix(): file_hash(p)
                                      for p in sorted(directory.rglob('*')) if p.is_file() and p.name != 'final.json'}
            write_json(directory / 'final.json', record)
            finished += 1
            if finished % 10 == 0:
                log(f'{model}/{method}: {finished} tasks recorded in this phase')
        slot['task'] = None
    try:
        while any(queues) or any(s and s['task'] for s in slots):
            for i, slot in enumerate(slots):
                if slot is None and queues[i]:
                    slot = slots[i] = launch(i)
                if slot is None:
                    continue
                if slot['pipe'].poll():
                    try:
                        response = slot['pipe'].recv()
                    except EOFError:
                        response = {'worker_crash': True}
                    if response.get('fatal'):
                        raise RuntimeError(f'Worker initialization/runtime failed:\n{response["fatal"]}')
                    if response.get('ready'):
                        slot['ready'] = True
                    elif slot['task'] is not None:
                        if response.get('worker_crash'):
                            response = {'status': 'worker_crash', 'correct': False, 'retryable': True}
                        finish(i, slot, response)
                elapsed = time.monotonic() - slot['started']
                if not slot['ready'] and elapsed > args.startup_timeout:
                    raise TimeoutError('Worker initialization timeout')
                if slot['task'] is not None and (elapsed > args.task_timeout or not slot['process'].is_alive()):
                    crashed = not slot['process'].is_alive()
                    stop_group(slot['process'])  # Freeze all writers before checksumming terminal artifacts.
                    finish(i, slot, {'status': 'worker_crash' if crashed else 'task_budget_exceeded',
                                     'correct': False, 'retryable': crashed})
                    slot['pipe'].close()
                    slots[i] = None
                    continue
                if not slot['process'].is_alive():
                    if not slot['ready']:
                        raise RuntimeError('Worker died before initialization completed')
                    slot['pipe'].close()
                    slots[i] = None
                    continue
                if slot['ready'] and slot['task'] is None and queues[i]:
                    task = queues[i].popleft()
                    directory = Path(settings['run_dir']) / task['record_dir']
                    existing = sorted(directory.glob('attempt-*'))
                    task['attempt'] = max([int(p.name.split('-')[-1]) for p in existing], default=0) + 1
                    slot['task'], slot['started'] = task, time.monotonic()
                    slot['pipe'].send(task)
            time.sleep(0.1)
    finally:
        for slot in slots:
            if slot:
                stop_group(slot['process'])
                slot['pipe'].close()


def read_call_records(path):
    records, partial = [], 0
    lines = path.read_bytes().splitlines(keepends=True)
    for i, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError):
            if i == len(lines) - 1 and not line.endswith(b'\n'):
                partial += 1  # Keep original bytes; explicitly report a record interrupted by process termination.
            else:
                raise ValueError(f'Corrupt complete request log line in {path}: {i+1}')
    return records, partial


def summarize(root, tasks, args):
    groups, profile_groups, all_rows = {}, {}, []
    missing = 0
    for task in tasks:
        directory = root / task['record_dir']
        path = directory / 'final.json'
        row = read_json(path) if path.exists() else {'status': 'missing', 'correct': False, 'profile_id': 'missing'}
        missing += int(row['status'] == 'missing')
        inference = read_json(directory / 'inference.json') if (directory / 'inference.json').exists() else None
        gross_usage = []
        partial_logs, unresolved_calls = 0, 0
        for call_path in directory.glob('attempt-*/calls.jsonl'):
            calls, partial = read_call_records(call_path)
            partial_logs += partial
            for call in calls:
                if call.get('usage'):
                    gross_usage.append(call['usage']['total_tokens'])
        for start_path in directory.glob('attempt-*/calls-started.jsonl'):
            starts, partial = read_call_records(start_path)
            partial_logs += partial
            end_path = start_path.parent / 'calls.jsonl'
            outcomes = read_call_records(end_path)[0] if end_path.exists() else []
            unresolved_calls += max(0, len(starts) - len(outcomes))
        entry = {'task_key': task['task_key'], 'model': task['model'], 'method': task['method'],
                 'repeat_seed': task['repeat_seed'], 'domain': task['instance']['dataset'],
                 'instance_id': task['instance']['instance_id'], 'is_calibration_query': task['is_calibration_query'],
                 'status': row['status'], 'correct': row['correct'], 'profile_id': row['profile_id'],
                 'latency_seconds': inference['latency_seconds'] if inference else None,
                 'total_tokens': inference['usage']['total_tokens'] if inference and inference['usage']['usage_complete'] else None,
                 'gross_known_tokens': sum(gross_usage), 'interrupted_log_records': partial_logs,
                 'unresolved_started_calls': unresolved_calls}
        all_rows.append(entry)
        for domain in [task['instance']['dataset'], 'OVERALL']:
            key = (task['model'], task['method'], task['repeat_seed'], domain, 'heldout')
            groups.setdefault(key, []).append(entry)
        key = (task['model'], task['method'], task['repeat_seed'], row['profile_id'])
        profile_groups.setdefault(key, []).append(entry)

    def aggregate(entries):
        latencies = [r['latency_seconds'] for r in entries if r['latency_seconds'] is not None]
        tokens = [r['total_tokens'] for r in entries if r['total_tokens'] is not None]
        profiles = sorted(set(r['profile_id'] for r in entries))
        return {'planned': len(entries), 'correct': sum(r['correct'] for r in entries),
                'success': sum(r['correct'] for r in entries) / len(entries),
                'statuses': dict(Counter(r['status'] for r in entries)), 'completed_inference': len(latencies),
                'latency_mean': float(np.mean(latencies)) if latencies and len(profiles) == 1 else None,
                'latency_p50_p95': np.quantile(latencies, [0.5, 0.95]).tolist() if latencies and len(profiles) == 1 else None,
                'tokens_mean': float(np.mean(tokens)) if tokens and len(tokens) == len(latencies) else None,
                'usage_records': len(tokens), 'gross_known_tokens': sum(r['gross_known_tokens'] for r in entries),
                'interrupted_log_records': sum(r['interrupted_log_records'] for r in entries),
                'unresolved_started_calls': sum(r['unresolved_started_calls'] for r in entries),
                'profiles': profiles}
    results = [{**dict(zip(['model', 'method', 'repeat_seed', 'domain', 'subset'], key)), **aggregate(rows)}
               for key, rows in groups.items()]
    costs = [{**dict(zip(['model', 'method', 'repeat_seed', 'profile_id'], key)), **aggregate(rows)}
             for key, rows in profile_groups.items()]
    write_jsonl(root / 'per_task.jsonl', all_rows)
    write_json(root / 'summary.json', {'results': results, 'cost_by_profile': costs,
                                      'latency_boundary': 'online skill access through final inference, excluding scoring/model/index initialization',
                                      'benchmark_query_embeddings': 'reused from verified cache; no runtime encoding',
                                      'toolqa_embeddings': ('ToolQA corpus indexes precomputed once into a verified CPU cache; live query vectors encoded on CPU'
                                                           if 'toolqa' in args.domains else 'not_used')})
    columns = ['model', 'method', 'repeat_seed', 'domain', 'subset', 'planned', 'correct', 'success',
               'completed_inference', 'latency_mean', 'tokens_mean', 'usage_records']
    with (root / 'summary.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    reference = args.repeat_seeds[0]
    split = read_json(root / 'split.json')
    lines = ['# SRA-Bench end-to-end results (held-out test only)', '',
             f"Seed={reference}; calibration={len(split['calibration_query_ids'])} ({split['ratio']:.1%}), "
             f"held-out queries evaluated={len(args.evaluated_test_query_ids)}; "
             f"full benchmark test pool={len(split['test_query_ids'])} ({1-split['ratio']:.1%}); "
             f"smoke limit/domain={args.limit_per_domain}.", '',
             '| Model | Method | Overall % | Completed inference / planned | Latency s | Tokens |',
             '|---|---|---:|---:|---:|---:|']
    for row in results:
        if row['domain'] == 'OVERALL' and row['subset'] == 'heldout' and row['repeat_seed'] == reference:
            latency = f'{row["latency_mean"]:.2f}' if row['latency_mean'] is not None else 'NA'
            tokens = f'{row["tokens_mean"]:.0f}' if row['tokens_mean'] is not None else 'NA'
            lines.append(f'| {row["model"]} | {row["method"]} | {100*row["success"]:.2f} | '
                         f'{row["completed_inference"]}/{row["planned"]} | {latency} | {tokens} |')
    (root / 'agent_table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    stability = []
    for model in args.models:
        for method in args.methods:
            values = [r['success'] for r in results if r['model'] == model and r['method'] == method and
                      r['domain'] == 'OVERALL' and r['subset'] == 'heldout']
            stability.append({'model': model, 'method': method, 'mean_success': float(np.mean(values)),
                              'sample_std': float(np.std(values, ddof=1)) if len(values) > 1 else None,
                              'repeat_seeds': args.repeat_seeds})
    write_json(root / 'stability.json', stability)
    errors = sum(r['status'] != 'completed' for r in all_rows)
    split = read_json(root / 'split.json')
    expected_query_ids = set(args.evaluated_test_query_ids)
    expected_cells = {(model, method, seed, query_id)
                      for model in args.models for method in args.methods for seed in args.repeat_seeds
                      for query_id in expected_query_ids}
    observed_cells = {(task['model'], task['method'], task['repeat_seed'],
                       str(task['instance']['instance_id'])) for task in tasks}
    expected_task_runs = len(expected_cells)
    coverage = (observed_cells == expected_cells and len(tasks) == expected_task_runs and
                missing == 0 and errors == 0)
    write_json(root / 'verification.json', {'planned_task_runs': len(tasks),
                                           'expected_task_runs': expected_task_runs, 'missing': missing,
                                           'noncompleted_tasks': errors,
                                           'calibration_queries': len(split['calibration_query_ids']),
                                           'test_queries_in_split': len(split['test_query_ids']),
                                           'test_queries_evaluated': len(expected_query_ids),
                                           'calibration_ratio': split['ratio'], 'split_hash': split['split_hash'],
                                           'test_task_coverage': coverage,
                                           'status': 'SMOKE_RECORDED' if args.limit_per_domain else
                                                     ('E2E_COMPLETE' if coverage else 'E2E_RECORDED_WITH_ERRORS'),
                                           'created_utc': now()})
    if not coverage:
        raise RuntimeError(f'Test task coverage failed: expected {expected_task_runs}, planned {len(tasks)}, '
                           f'missing records {missing}, noncompleted records {errors}')


def main(argv=None):
    # All models and benchmark inputs are local; vLLM only serves loopback requests.
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      HF_HUB_DISABLE_TELEMETRY='1', VLLM_NO_USAGE_STATS='1', TOKENIZERS_PARALLELISM='false')
    args = parser().parse_args(argv)
    if min(args.num_gpus, args.tp_size, args.workers_per_replica, args.cpu_threads, args.max_tokens,
           args.max_steps, args.context_length, args.task_timeout, args.tool_timeout, args.request_timeout) <= 0:
        raise ValueError('GPU counts, budgets, context and concurrency must be positive')
    if args.num_gpus % args.tp_size or not 0 < args.gpu_memory_utilization < 1 or args.max_retries < 0:
        raise ValueError('num-gpus must be divisible by tp-size; memory utilization in (0,1); retries >= 0')
    if args.limit_per_domain < 0 or args.temperature < 0:
        raise ValueError('Invalid smoke limit/temperature')
    if not 0 < args.calibration_ratio < 1 or args.split_seed < 0 or args.split_seed >= 2**32:
        raise ValueError('Calibration ratio must be between 0 and 1 and split seed in [0, 2**32)')
    for values in [args.models, args.methods, args.domains]:
        if len(values) != len(set(values)):
            raise ValueError('Repeated model/method/domain')
    data = load_dataset('sra_bench', args.data_root.resolve())
    _, _, split = make_split(data, args.calibration_ratio, args.split_seed)
    test_ids = set(split['test_query_ids'])
    if 'skillcrop' in args.methods:
        if args.embedding_run_dir is None:
            raise ValueError('--embedding-run-dir is required when SkillCROP uses the existing embedding cache')
        args.embedding_source_manifest = inspect_embedding_source(args.embedding_run_dir, data)
    else:
        args.embedding_source_manifest = None
    if 'toolqa' in args.domains and not args.allow_toolqa_runtime_embedding:
        raise ValueError('ToolQA official text tools create corpus/query embeddings at runtime. To preserve the '
                         'existing-embedding-only rule, exclude toolqa or explicitly pass '
                         '--allow-toolqa-runtime-embedding after approving that separate ToolQA path.')
    if 'toolqa' in args.domains and args.tool_embedding_model_path is None:
        raise ValueError('--tool-embedding-model-path is required when ToolQA runtime embeddings are explicitly enabled')
    instances = []
    for domain in args.domains:
        rows = sorted(read_json(args.data_root / 'instances' / f'{domain}.json'),
                      key=lambda x: str(x['instance_id']))
        instances.extend(rows[:args.limit_per_domain] if args.limit_per_domain else rows)
    instance_ids = [str(instance['instance_id']) for instance in instances]
    if len(instance_ids) != len(set(instance_ids)):
        raise ValueError('Duplicate instance IDs across selected domains')
    selected_test_ids = sorted(set(instance_ids) & test_ids)
    if not args.limit_per_domain and set(args.domains) == set(SRA_DOMAINS) and set(selected_test_ids) != test_ids:
        raise ValueError('Full-domain task IDs do not cover the complete held-out split')
    args.evaluated_test_query_ids = selected_test_ids
    artifact_spec = {'k': 6, 'rank': 2, 'fit_seed': 42, 'split_hash': split['split_hash'],
                     'calibration_ratio': args.calibration_ratio, 'split_seed': args.split_seed,
                     'embedding_source': args.embedding_source_manifest,
                     'dimension': 1024} if 'skillcrop' in args.methods else None
    code_root = args.official_root / 'src' / 'sragents'
    if not code_root.is_dir():
        raise ValueError('Missing official SR-Agents code directory')
    official_hash = digest({p.relative_to(code_root).as_posix(): file_hash(p) for p in sorted(code_root.rglob('*.py'))})
    if 'toolqa' in args.domains:
        required = ['flights/Combined_Flights_2022.csv', 'coffee/coffee_price.csv', 'airbnb/Airbnb_Open_Data.csv',
                    'yelp/yelp_academic_dataset_business.json', 'dblp/paper_net.pkl', 'dblp/author_net.pkl',
                    'dblp/title2id_dict.pkl', 'dblp/author2id_dict.pkl', 'dblp/id2title_dict.pkl',
                    'dblp/id2author_dict.pkl', 'agenda/agenda_descriptions_merged.jsonl', 'scirex/Preprocessed_Scirex.jsonl']
        external = {name: file_hash(args.toolqa_data_dir / name) for name in required}
    else:
        external = {}
    config = {'experiment': 'sra_agent', 'data_hash': data.fingerprint, 'official_code_hash': official_hash,
              'runner_code_hash': code_hash(), 'artifact_protocol': artifact_spec,
              'calibration_ratio': args.calibration_ratio, 'split_seed': args.split_seed,
              'split_hash': split['split_hash'], 'n_calibration_queries': len(split['calibration_query_ids']),
              'n_test_queries': len(split['test_query_ids']),
              'n_test_queries_evaluated': len(args.evaluated_test_query_ids),
              'embedding_source': args.embedding_source_manifest,
              'allow_toolqa_runtime_embedding': args.allow_toolqa_runtime_embedding,
              'external_data_hashes': external,
              'models': args.models, 'methods': args.methods, 'domains': args.domains, 'repeat_seeds': args.repeat_seeds,
              'limit_per_domain': args.limit_per_domain, 'temperature': args.temperature, 'max_tokens': args.max_tokens,
              'context_length': args.context_length, 'max_steps': args.max_steps, 'task_timeout': args.task_timeout,
              'tool_timeout': args.tool_timeout, 'request_timeout': args.request_timeout, 'max_retries': args.max_retries,
              'selection_policy': 'official temperature=0 max_tokens=64 up to three parse attempts then rank-1 fallback',
              'overflow_policy': 'record explicit failure, no implicit prompt truncation', 'thinking': False}
    root = args.run_dir.resolve()
    if args.resume_allow_runner_code_mismatch and not args.resume:
        raise ValueError('--resume-allow-runner-code-mismatch requires --resume')
    config = initialize(root, config, args.resume, args.resume_allow_runner_code_mismatch)
    tasks = build_tasks(instances, args.models, args.methods, args.repeat_seeds, test_ids)
    expected_task_runs = (len(args.evaluated_test_query_ids) * len(args.models) *
                          len(args.methods) * len(args.repeat_seeds))
    if len(tasks) != expected_task_runs:
        raise ValueError(f'Planned {len(tasks)} task-runs, expected {expected_task_runs} from held-out IDs')
    with run_lock(root):
        reservation_stack = ExitStack()
        reservation_endpoints = None
        reservation_model = None
        try:
            write_json(root / 'split.json', split)
            write_jsonl(root / 'planned_tasks.jsonl', ({k: t[k] for k in t if k != 'instance'} |
                         {'instance_id': t['instance']['instance_id'], 'domain': t['instance']['dataset']} for t in tasks))
            environment_hash = save_environment(root)
            write_json(root / 'status.json', {'status': 'PREPARED', 'task_runs': len(tasks), 'created_utc': now()})
            log(f'Planned {len(tasks)} task-runs; models={args.models}; methods={args.methods}')
            if args.stage == 'prepare':
                return
            if sys.platform != 'linux':
                raise RuntimeError('Agent execution requires Linux for resource limits and isolated process supervision')
            artifact = prepare_agent_retrieval(args, data, root) if 'skillcrop' in args.methods else None
            models = {m: getattr(args, f'{m}_model_path') for m in args.models}
            tool_model_manifest = None
            toolqa_embedding_cache_manifest = None
            if args.stage != 'evaluate':
                if any(path is None for path in models.values()):
                    raise ValueError('Supply local model paths for every selected agent model')
                if 'toolqa' in args.domains:
                    if args.tool_embedding_model_path is None:
                        raise ValueError('--tool-embedding-model-path is required; no automatic model download')
                    tool_model_manifest = model_fingerprint(args.tool_embedding_model_path)
                    args.toolqa_embedding_cache_dir = (args.toolqa_embedding_cache_dir or
                                                       (root / 'toolqa_embedding_cache')).resolve()
                    if importlib.util.find_spec('vllm') is None:
                        raise RuntimeError('vLLM is not installed in the selected Linux runtime')
                    devices = selected_devices(args.num_gpus, args.gpu_ids)
                    reservation_model = args.models[0]
                    log(f'Reserving selected GPUs with {MODEL_NAMES[reservation_model]} before ToolQA cache preparation')
                    reservation_endpoints = reservation_stack.enter_context(
                        servers(models[reservation_model], MODEL_NAMES[reservation_model], devices, args, root))
                    toolqa_embedding_cache_manifest = prepare_toolqa_embedding_cache(args, tool_model_manifest)
                    log('ToolQA indexes are cached; continuing with the resident model')
                execution = {'retrieval_artifact': artifact,
                             'embedding_cache': artifact.get('embedding_source') if artifact else None,
                             'model_manifests': {m: model_fingerprint(path) for m, path in models.items()}}
                if 'toolqa' in args.domains:
                    execution['tool_model'] = tool_model_manifest
                    execution['toolqa_embedding_cache'] = toolqa_embedding_cache_manifest
                execution['packages'] = environment()['all_packages']
                if (root / 'execution.json').exists() and read_json(root / 'execution.json') != execution:
                    raise ValueError('Model snapshots or software versions changed; create a new run')
                write_json(root / 'execution.json', execution)
                devices = selected_devices(args.num_gpus, args.gpu_ids)
            else:
                execution = read_json(root / 'execution.json')
                if execution.get('retrieval_artifact') != artifact:
                    raise ValueError('Stored retrieval artifact differs from the original inference run')
                devices = ()
            config_hash = digest({'config': config, 'execution': execution})
            profile = {'num_gpus': args.num_gpus, 'visible_gpu_ids': args.gpu_ids,
                       'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'), 'tp_size': args.tp_size,
                       'workers_per_replica': args.workers_per_replica, 'cpu_threads': args.cpu_threads,
                       'memory_utilization': args.gpu_memory_utilization,
                       'benchmark_embeddings': 'reused_cached_vectors',
                       'gpu_reservation_during_toolqa_cache': bool('toolqa' in args.domains and args.allow_toolqa_runtime_embedding),
                       'toolqa_runtime_embedding': bool('toolqa' in args.domains and args.allow_toolqa_runtime_embedding),
                       'prefix_cache': False, 'environment_hash': environment_hash}
            if devices:
                import torch
                profile['gpus'] = [{'visible_ordinal': i, 'name': torch.cuda.get_device_properties(i).name,
                                    'uuid': str(getattr(torch.cuda.get_device_properties(i), 'uuid', 'unavailable')),
                                    'total_memory': torch.cuda.get_device_properties(i).total_memory} for i in devices]
            profile_id = digest(profile)
            write_json(root / 'profiles' / f'{profile_id}.json', profile)
            settings = {**vars(args), 'toolqa_embedding_cache_manifest': toolqa_embedding_cache_manifest,
                        'retrieval_dir': str(root / 'retrieval'), 'run_dir': str(root), 'config_hash': config_hash, 'profile_id': profile_id,
                        'worker_cpu_threads': max(1, args.cpu_threads // max(1, args.num_gpus // args.tp_size * args.workers_per_replica)),
                        'corpus_path': str(args.data_root / 'corpus' / 'corpus.json')}
            settings = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in settings.items()}
            for model in args.models:
                settings['model_path'] = str(models[model].resolve()) if models[model] else None
                if args.stage == 'evaluate':
                    for method in args.methods:
                        phase([t for t in tasks if t['model'] == model and t['method'] == method], settings,
                              [None], MODEL_NAMES[model], method, args)
                elif reservation_endpoints is not None and model == reservation_model:
                    for method in args.methods:
                        phase([t for t in tasks if t['model'] == model and t['method'] == method], settings,
                              reservation_endpoints, MODEL_NAMES[model], method, args)
                    reservation_stack.close()
                    reservation_endpoints = None
                else:
                    if importlib.util.find_spec('vllm') is None:
                        raise RuntimeError('vLLM is not installed in the selected Linux runtime')
                    with servers(models[model], MODEL_NAMES[model], devices, args, root) as endpoints:
                        for method in args.methods:
                            phase([t for t in tasks if t['model'] == model and t['method'] == method], settings,
                                  endpoints, MODEL_NAMES[model], method, args)
            summarize(root, tasks, args)
            write_json(root / 'status.json', {'status': 'FINISHED', 'created_utc': now()})
        except Exception as exc:
            write_json(root / 'status.json', {'status': 'FAILED', 'error': f'{type(exc).__name__}: {exc}', 'created_utc': now()})
            raise
        finally:
            reservation_stack.close()


if __name__ == '__main__':
    main()
