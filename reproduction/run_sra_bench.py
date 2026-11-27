#!/usr/bin/env python3
"""sra_bench: independent main retrieval reproduction.

Standalone implementation: no imports from another experiment or shared local package.
Data, local model snapshots and (for agents) official evaluation sources remain external.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from dataclasses import dataclass, field
from itertools import product
import argparse
import csv
import traceback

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


def _worker(job):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['VLLM_NO_USAGE_STATS'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['OMP_NUM_THREADS'] = str(job['cpu_threads'])
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(job['cpu_threads'])
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cpu' if job['device'] is None else f'cuda:{job["device"]}'
    dtype = torch.float32 if device == 'cpu' else torch.bfloat16
    started = time.perf_counter()
    model = SentenceTransformer(job['model_path'], device=device, local_files_only=True,
                                trust_remote_code=False,
                                model_kwargs={'torch_dtype': dtype, 'attn_implementation': 'sdpa'})
    prompt = job['query_instruction'] if job['query_instruction'] is not None else model.prompts.get('query')
    if not prompt:
        raise ValueError('No query instruction found; supply --query-instruction or a complete model snapshot')
    dim = model.get_sentence_embedding_dimension()
    if dim != job['dimension']:
        raise ValueError(f'Expected {job["dimension"]} embedding dimensions, got {dim}')
    indices, vectors, lengths, kinds = [], [], [], []
    for kind, path in [('skill', job['skills_path']), ('query', job['queries_path'])]:
        model.max_seq_length = job['skill_max_length'] if kind == 'skill' else job['query_max_length']
        batch, batch_ids = [], []

        def flush():
            if not batch:
                return
            full = [(prompt + s) if kind == 'query' else s for s in batch]
            encoded = model.encode(batch, batch_size=job['batch_size'], prompt=prompt if kind == 'query' else '',
                                   normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
            # Count original lengths separately; encoding itself always uses frozen max_length.
            tokenized = model.tokenizer(full, add_special_tokens=True, truncation=False,
                                        padding=False, return_attention_mask=False)
            lengths.extend(len(ids) for ids in tokenized['input_ids'])
            indices.extend(batch_ids)
            vectors.extend(np.asarray(encoded, dtype=np.float32))
            kinds.extend([0 if kind == 'skill' else 1] * len(batch))
            batch.clear()
            batch_ids.clear()

        for i, row in enumerate(read_jsonl(path)):
            if i % job['shards'] != job['rank']:
                continue
            batch.append(row['text'])
            batch_ids.append(i)
            if len(batch) == job['batch_size']:
                flush()
        flush()
    device_info = {'device': device}
    if job['device'] is not None:
        p = torch.cuda.get_device_properties(job['device'])
        device_info.update(name=p.name, total_memory=p.total_memory,
                           uuid=str(getattr(p, 'uuid', 'unavailable')),
                           max_memory_allocated=torch.cuda.max_memory_allocated(job['device']))
    save_npz(job['output'], indices=np.array(indices, dtype=np.int64), vectors=np.array(vectors, dtype=np.float32).reshape(-1, dim),
             token_lengths=np.array(lengths, dtype=np.int64), kinds=np.array(kinds, dtype=np.int8))
    return {'shard': job['rank'], 'rows': len(indices), 'dimension': dim, 'query_prompt': prompt,
            'seconds': time.perf_counter() - started, 'dtype': str(dtype), 'device': device_info,
            'file': job['output'], 'contract_hash': job['contract_hash']}


def encode(root, dataset, args, devices):
    root = Path(root)
    fingerprint = model_fingerprint(args.model_path)
    contract = {'model_hash': fingerprint['model_hash'], 'data_hash': dataset.fingerprint,
                'skill_max_length': args.skill_max_length, 'query_max_length': args.query_max_length,
                'dimension': args.dimension,
                'query_instruction': args.query_instruction, 'normalization': 'L2',
                'dtype': 'float32_cpu' if not devices else 'bfloat16_cuda', 'attention': 'sdpa'}
    receipt = root / 'encoding.json'
    if receipt.exists():
        previous = read_json(receipt)
        if previous['contract'] != contract:
            raise ValueError('Encoding contract changed; create a fresh run')
        load_embeddings(root, dataset, args)
        log('Verified and reused completed embeddings from this run only')
        return
    jobs = []
    count = len(devices) or 1
    for rank in range(count):
        output = root / 'encoding_shards' / f'shard-{rank}-of-{count}.npz'
        jobs.append({'rank': rank, 'shards': count, 'device': devices[rank] if devices else None,
                     'model_path': str(Path(args.model_path).resolve()),
                     'skill_max_length': args.skill_max_length, 'query_max_length': args.query_max_length,
                     'dimension': args.dimension, 'query_instruction': args.query_instruction,
                     'batch_size': args.batch_size, 'skills_path': str(root / 'normalized' / 'skills.jsonl'),
                     'queries_path': str(root / 'normalized' / 'queries.jsonl'), 'output': str(output),
                     'cpu_threads': max(1, args.cpu_threads // count), 'contract_hash': digest(contract)})
    log(f'Encoding from original text with {count} workers; GPU ordinals={devices}')
    if devices:
        with ProcessPoolExecutor(max_workers=count, mp_context=multiprocessing.get_context('spawn')) as pool:
            metadata = list(pool.map(_worker, jobs))
    else:
        metadata = [_worker(jobs[0])]
    if len({m['query_prompt'] for m in metadata}) != 1:
        raise ValueError('Workers disagree on actual query instruction')
    ns, nq = len(dataset.skills), len(dataset.queries)
    skills = np.empty((ns, args.dimension), dtype=np.float32)
    queries = np.empty((nq, args.dimension), dtype=np.float32)
    skill_lengths, query_lengths = np.empty(ns, dtype=np.int64), np.empty(nq, dtype=np.int64)
    seen = [np.zeros(ns, dtype=np.int8), np.zeros(nq, dtype=np.int8)]
    for job in jobs:
        with np.load(job['output'], allow_pickle=False) as part:
            for kind, dest, lengths in [(0, skills, skill_lengths), (1, queries, query_lengths)]:
                mask = part['kinds'] == kind
                indices = part['indices'][mask]
                if len(np.unique(indices)) != len(indices) or np.any(seen[kind][indices]):
                    raise ValueError('Duplicated encoding rows')
                dest[indices] = part['vectors'][mask]
                lengths[indices] = part['token_lengths'][mask]
                seen[kind][indices] += 1
    if not all(np.all(s == 1) for s in seen):
        raise ValueError('Missing encoding rows')
    skills, queries = normalize(skills), normalize(queries)
    save_npz(root / 'embeddings.npz', skills=skills, queries=queries,
             skill_token_lengths=skill_lengths, query_token_lengths=query_lengths)
    def length_stats(lengths, max_length):
        return {'count': len(lengths), 'quantiles': np.quantile(lengths, [0, 0.5, 0.9, 0.95, 1]).tolist(),
                'max_length': max_length, 'truncated': int((lengths > max_length).sum())}
    write_json(root / 'model_manifest.json', fingerprint)
    write_json(receipt, {'contract': contract, 'actual_query_prompt': metadata[0]['query_prompt'],
                         'workers': metadata, 'embeddings_sha256': file_hash(root / 'embeddings.npz'),
                         'token_lengths': {'skills': length_stats(skill_lengths, args.skill_max_length),
                                           'queries': length_stats(query_lengths, args.query_max_length),
                                           'query_domains': {d: length_stats(query_lengths[np.array(dataset.domains) == d],
                                                                             args.query_max_length)
                                                             for d in sorted(set(dataset.domains))}}})


def load_embeddings(root, dataset, args):
    root = Path(root)
    receipt = read_json(root / 'encoding.json')
    contract = receipt['contract']
    if contract['data_hash'] != dataset.fingerprint or contract['dimension'] != args.dimension:
        raise ValueError('Embedding data/dimension mismatch')
    if (contract['skill_max_length'] != args.skill_max_length or
            contract['query_max_length'] != args.query_max_length or
            contract['query_instruction'] != args.query_instruction):
        raise ValueError('Embedding preprocessing parameters changed')
    if file_hash(root / 'embeddings.npz') != receipt['embeddings_sha256']:
        raise ValueError('Embedding checksum mismatch')
    with np.load(root / 'embeddings.npz', allow_pickle=False) as arrays:
        skills, queries = arrays['skills'], arrays['queries']
    if skills.shape != (len(dataset.skills), args.dimension) or queries.shape != (len(dataset.queries), args.dimension):
        raise ValueError('Embedding shape mismatch')
    return normalize(skills), normalize(queries)


# ========================================================================
# Retrieval baselines and SkillCROP
# ========================================================================

PRIMARY_METHODS = ['tfidf', 'bm25', 'raw_dense', 'centering', 'abtt', 'zca',
                   'csls_adapted', 'cbie', 'dense_prf', 'rrf', 'skillcrop']


ALL_METHODS = PRIMARY_METHODS + ['csls_crossview']


def kmeans(array, k, seed):
    from sklearn.cluster import KMeans
    if len(array) < k or len(np.unique(array, axis=0)) < k:
        raise ValueError(f'Not enough distinct fitting points for K={k}')
    return KMeans(n_clusters=k, random_state=seed, n_init=10,
                  algorithm='lloyd', max_iter=300, tol=1e-4).fit(array)


def principal_directions(array, max_rank, demean):
    x = np.asarray(array, dtype=np.float64)
    mean = x.mean(axis=0) if demean else np.zeros(x.shape[1], dtype=np.float64)
    x = x - mean
    eigenvalues, vectors = np.linalg.eigh(x.T @ x / len(x))
    order = np.argsort(eigenvalues)[::-1][:max_rank]
    return mean, vectors[:, order], eigenvalues[order]


def project(x, mean, basis):
    x = np.asarray(x, dtype=np.float64) - mean
    return normalize(x - (x @ basis) @ basis.T)


@dataclass
class Prepared:
    method: str
    config: dict
    suite: 'Suite'
    arrays: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def transform(self, x):
        a = self.arrays
        if self.method in {'raw_dense', 'rrf', 'csls_adapted', 'csls_crossview'}:
            return normalize(x)
        if self.method == 'zca':
            return normalize((np.asarray(x, dtype=np.float64) - a['mean']) @ a['whitening'])
        if self.method == 'cbie':
            x = np.asarray(x, dtype=np.float64) - a['skill_mean']
            # Local deployment uses its own cluster assignment; no test statistics are fitted.
            centers = a['centers']
            distances = (x * x).sum(axis=1)[:, None] + (centers * centers).sum(axis=1)[None, :] - 2 * x @ centers.T
            labels = distances.argmin(axis=1)
            output = np.empty_like(x)
            for c in range(len(a['centers'])):
                mask = labels == c
                y = x[mask] - a['local_means'][c]
                u = a['local_bases'][c]
                output[mask] = y - (y @ u) @ u.T
            return normalize(output)
        return project(x, a['mean'], a['basis'])

    def rank(self, q, texts, depth):
        suite = self.suite
        if self.method in {'tfidf', 'bm25'}:
            return suite.lexical(self.method).rank(texts, depth, suite.block_size)
        if self.method == 'rrf':
            dense, _ = suite.rank(q, suite.skills, 1000)
            sparse, _ = suite.lexical('bm25').rank(texts, 1000, suite.block_size)
            rankings = np.empty((len(q), min(depth, len(suite.skills))), dtype=np.int64)
            scores = np.empty_like(rankings, dtype=np.float32)
            for i, (r1, r2) in enumerate(zip(dense, sparse)):
                ids, inverse = np.unique(np.concatenate([r1, r2]), return_inverse=True)
                weights = np.concatenate([1 / (60 + np.arange(1, len(r1) + 1)),
                                          1 / (60 + np.arange(1, len(r2) + 1))])
                values = np.bincount(inverse, weights=weights, minlength=len(ids))
                order = np.lexsort((ids, -values))[:rankings.shape[1]]
                rankings[i], scores[i] = ids[order], values[order]
            return rankings, scores
        if self.method == 'dense_prf':
            mean = self.arrays['mean']
            skills = suite.skills.astype(np.float64) - mean
            queries = np.asarray(q, dtype=np.float64) - mean
            first, _ = suite.rank(queries, skills, self.config['m'])
            expanded = queries + self.config['beta'] * skills[first].mean(axis=1)
            return suite.rank(expanded, skills, depth)
        if self.method.startswith('csls_'):
            _, rows = suite.rank(q, suite.cal_queries if self.method == 'csls_adapted' else suite.skills, 20)
            return dense_rank(q, suite.skills, depth, devices=suite.devices, block_size=suite.block_size,
                              multiplier=2, column_penalty=self.arrays['density'], row_penalty=rows.mean(axis=1))
        return suite.rank(self.transform(q), self.arrays['transformed_skills'], depth)

    def save(self, path):
        # transformed skills are also saved: a deployed artifact can be replayed directly.
        metadata = {'method': self.method, 'config': self.config, **self.metadata}
        save_npz(path, metadata_json=np.array(json.dumps(metadata, allow_nan=False)), **self.arrays)


class Suite:
    """Fitting receives calibration TEXT/embeddings only, never any test queries or labels."""
    def __init__(self, skills, cal_queries, skill_texts, seed=42, devices=(), block_size=128,
                 k_values=(1, 2, 4, 6, 8, 13, 20), r_values=(1, 2, 3, 5, 8)):
        self.skills = normalize(skills) if skills is not None else None
        self.cal_queries = normalize(cal_queries) if cal_queries is not None else None
        self.texts = skill_texts
        self.seed, self.devices, self.block_size = seed, devices, block_size
        self.k_values, self.r_values = list(k_values), list(r_values)
        self.cache = {}

    def rank(self, queries, skills, depth):
        return dense_rank(queries, skills, depth, self.devices, self.block_size)

    def lexical(self, method):
        key = ('lexical', method)
        if key not in self.cache:
            self.cache[key] = LexicalIndex(self.texts, method)
        return self.cache[key]

    def candidates(self, method):
        if method == 'skillcrop':
            return [{'k': k, 'rank': r} for k, r in product(self.k_values, self.r_values)]
        if method == 'cbie':
            return [{'fit_pool': pool, 'k': k, 'rank': r}
                    for pool, k, r in product(['skills', 'skills_cal'], self.k_values, self.r_values)]
        if method == 'abtt':
            return [{'rank': r, 'fit_pool': 'skills_cal'} for r in [1, 2, 3, 5, 10]]
        if method == 'dense_prf':
            return [{'m': m, 'beta': beta} for m, beta in product([3, 5, 10], [0.25, 0.5, 1.0])]
        return [{}]

    def fit(self, method, config):
        prepared = Prepared(method, config, self)
        if method in {'tfidf', 'bm25'}:
            self.lexical(method)
            prepared.metadata['tokenizer'] = 'lowercase [a-z0-9]+'
            return prepared
        if self.skills is None or self.cal_queries is None:
            raise ValueError(f'{method} requires freshly encoded embeddings')
        skills, cal = self.skills.astype(np.float64), self.cal_queries.astype(np.float64)
        mean = skills.mean(axis=0)
        dimension = skills.shape[1]
        a = prepared.arrays
        if method in {'raw_dense', 'rrf'}:
            if method == 'rrf':
                self.lexical('bm25')
                prepared.metadata.update(rrf_constant=60, input_depth=1000, dense_mode='raw')
            a['transformed_skills'] = self.skills
        elif method == 'centering':
            a.update(mean=mean, basis=np.empty((dimension, 0)))
        elif method == 'abtt':
            if config['rank'] >= dimension:
                raise ValueError('ABTT would remove the entire embedding space')
            if 'abtt' not in self.cache:
                self.cache['abtt'] = principal_directions(np.vstack([skills, cal]), min(10, dimension), True)
            mu, directions, values = self.cache['abtt']
            a.update(mean=mu, basis=directions[:, :config['rank']])
            prepared.metadata['eigenvalues'] = values[:config['rank']].tolist()
        elif method == 'zca':
            fit = np.vstack([skills, cal])
            mu = fit.mean(axis=0)
            centered = fit - mu
            values, vectors = np.linalg.eigh(centered.T @ centered / len(fit))
            a.update(mean=mu, whitening=(vectors * (np.maximum(values, 1e-12) ** -0.5)) @ vectors.T)
            prepared.metadata.update(eigenvalue_floor=1e-12, fit_pool='skills_cal')
        elif method == 'dense_prf':
            a['mean'] = mean
        elif method.startswith('csls_'):
            key = ('density', method)
            if key not in self.cache:
                if method == 'csls_adapted':
                    if len(skills) < 2:
                        raise ValueError('CSLS requires multiple skills')
                    k = min(20, len(skills) - 1)
                    neighbors, values = self.rank(skills, skills, k + 1)
                    density = np.array([v[idx != i][:k].mean() for i, (idx, v) in enumerate(zip(neighbors, values))])
                else:
                    _, values = self.rank(skills, cal, 20)
                    density = values.mean(axis=1)
                self.cache[key] = density
            a['density'] = self.cache[key]
            prepared.metadata.update(k=20, density_pool='skills_excluding_self' if method == 'csls_adapted' else 'calibration_queries')
        elif method == 'skillcrop':
            k, rank = config['k'], config['rank']
            key = ('residual_regions', k)
            if key not in self.cache:
                centered_cal, centered_skills = cal - mean, skills - mean
                km = kmeans(normalize(centered_cal), k, self.seed)
                anchors, _ = self.rank(centered_cal, centered_skills, 1)
                residual = centered_cal - centered_skills[anchors[:, 0]]
                regions = []
                for c in range(k):
                    x = residual[km.labels_ == c]
                    if len(x) >= 2:
                        _, directions, values = principal_directions(x, max(self.r_values + [rank, 8]), False)
                    else:
                        directions, values = np.empty((dimension, 0)), np.empty(0)
                    regions.append((len(x), directions, values))
                self.cache[key] = km.cluster_centers_, regions
            centers, regions = self.cache[key]
            columns, diagnostics = [], []
            for c, (count, directions, values) in enumerate(regions):
                keep = count >= rank + 1
                diagnostics.append({'cluster': c, 'n_calibration': count, 'used': keep,
                                    'eigenvalues': values[:rank].tolist() if keep else []})
                if keep:
                    columns.append(directions[:, :rank])
            if not columns:
                raise ValueError('No region has R+1 calibration queries')
            vectors = np.hstack(columns)
            u, singular, _ = np.linalg.svd(vectors, full_matrices=False)
            tolerance = max(1e-7, np.finfo(np.float32).eps * max(vectors.shape) * singular[0])
            basis = u[:, singular > tolerance]
            if basis.shape[1] >= dimension:
                raise ValueError('Union projection would remove the entire embedding space')
            a.update(mean=mean, basis=basis, cluster_centers=centers)
            prepared.metadata.update(regions=diagnostics, union_rank=basis.shape[1],
                                     n_fit=sum(d['n_calibration'] for d in diagnostics if d['used']),
                                     residual_moment='uncentered', svd_tolerance=float(tolerance))
        elif method == 'cbie':
            key = ('cbie', config['fit_pool'], config['k'])
            if key not in self.cache:
                fit = skills - mean if config['fit_pool'] == 'skills' else np.vstack([skills, cal]) - mean
                km = kmeans(fit, config['k'], self.seed)
                local = []
                for c in range(config['k']):
                    x = fit[km.labels_ == c]
                    if len(x) < 2:
                        raise ValueError('CBIE region has fewer than two points')
                    local.append(principal_directions(x, max(self.r_values), True))
                self.cache[key] = km.cluster_centers_, local
            centers, local = self.cache[key]
            rank = config['rank']
            if rank >= dimension:
                raise ValueError('CBIE would remove the entire embedding space')
            a.update(skill_mean=mean, centers=centers,
                     local_means=np.stack([x[0] for x in local]),
                     local_bases=np.stack([x[1][:, :rank] for x in local]))
            prepared.metadata['adaptation'] = 'KMeans on unnormalized skill-mean-centered fit pool; route then local centering/PCA'
        else:
            raise ValueError(method)
        if method not in {'dense_prf', 'rrf', 'csls_adapted', 'csls_crossview'}:
            a['transformed_skills'] = prepared.transform(self.skills)
        return prepared


# ========================================================================
# Calibration, held-out evaluation and reporting
# ========================================================================

def integers(value):
    try:
        result = [int(s) for s in value.split(',')]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected comma-separated integers') from exc
    if not result or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError('Integer list must be nonempty and unique')
    return result


def parser(dataset):
    p = argparse.ArgumentParser(description=f'Fresh-data {dataset} retrieval reproduction; models are local-only')
    p.add_argument('--data-root', type=Path, default=BUNDLE / 'sra-bench')
    p.add_argument('--run-dir', type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--fresh', action='store_true', help='Require a new or empty run directory (default)')
    mode.add_argument('--resume', action='store_true', help='Continue this same run after fingerprint validation')
    p.add_argument('--stage', choices=['all', 'prepare', 'encode', 'evaluate'], default='all')
    p.add_argument('--model-path', type=Path, help='Complete local Qwen3-Embedding-0.6B snapshot; never downloaded')
    p.add_argument('--num-gpus', type=int, default=1, help='GPU worker count; explicitly use 0 for CPU')
    p.add_argument('--gpu-ids', help='Comma-separated ordinals within existing CUDA_VISIBLE_DEVICES')
    p.add_argument('--search-device', choices=['cpu', 'cuda'], default='cpu', help='Exact dense scoring backend')
    p.add_argument('--batch-size', type=int, default=16,
                   help='Texts per encoder batch per worker (default: 16); reduce to lower memory use')
    p.add_argument('--skill-max-length', type=int, default=8192,
                   help='Token cap for skill documents (default: 8192)')
    p.add_argument('--query-max-length', type=int, default=1024,
                   help='Token cap for queries, including the query instruction (default: 1024)')
    p.add_argument('--max-length', type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument('--dimension', type=int, default=1024)
    p.add_argument('--query-instruction', default=None, help='Override model query prompt explicitly; missing prompt is an error')
    p.add_argument('--calibration-ratio', type=float, default=0.1,
                   help='Held-out calibration fraction; default 0.1 gives a 1:9 calibration/test split')
    p.add_argument('--split-seed', type=int, default=42)
    p.add_argument('--fit-seeds', type=integers, default=[42, 0, 1, 2, 7])
    p.add_argument('--k-values', type=integers, default=[1, 2, 4, 6, 8, 13, 20])
    p.add_argument('--r-values', type=integers, default=[1, 2, 3, 5, 8])
    p.add_argument('--methods', nargs='+', choices=ALL_METHODS, default=ALL_METHODS)
    p.add_argument('--top-k', type=int, default=1000)
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--cpu-threads', type=int, default=16, help='Total BLAS thread budget for this run')
    p.add_argument('--bootstrap-resamples', type=int, default=10000)
    p.add_argument('--allow-small-dataset', action='store_true', help='DEBUG ONLY: permit non-benchmark fixture sizes')
    return p


def scientific_config(dataset, args, data_hash, split_hash):
    return {'dataset': dataset, 'data_hash': data_hash, 'split_hash': split_hash, 'code_hash': code_hash(),
            'skill_max_length': args.skill_max_length, 'query_max_length': args.query_max_length,
            'dimension': args.dimension, 'query_instruction': args.query_instruction,
            'calibration_ratio': args.calibration_ratio, 'split_seed': args.split_seed,
            'fit_seeds': args.fit_seeds, 'k_values': args.k_values, 'r_values': args.r_values,
            'methods': args.methods, 'top_k': args.top_k, 'bootstrap_resamples': args.bootstrap_resamples,
            'debug_only': args.allow_small_dataset, 'selection_metric': 'R@10',
            'tie_break': 'first registered candidate within 1e-12', 'text_fields': 'name\\ndescription\\ncontent',
            'csls_main_variant': 'skill-density adaptation; crossview reported separately'}


def initialize(root, config, resume):
    root = Path(root)
    if resume:
        if not (root / 'config.json').is_file():
            raise ValueError('--resume requires an initialized run with config.json')
        existing = read_json(root / 'config.json')
        if existing['scientific_config'] != config:
            keys = sorted(k for k in set(existing['scientific_config']) | set(config)
                          if existing['scientific_config'].get(k) != config.get(k))
            raise ValueError(f'Resume configuration/source/code mismatch: {keys}; create a new run')
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError(f'Refusing to overwrite nonempty run directory: {root}; use a new path or --resume')
        root.mkdir(parents=True, exist_ok=True)
        write_json(root / 'config.json', {'created_utc': now(), 'config_hash': digest(config),
                                          'scientific_config': config})


def completed(path, config_hash):
    if not path.is_file():
        return False
    result = read_json(path)
    if result['config_hash'] != config_hash:
        raise ValueError(f'Result config hash mismatch: {path}')
    for name, expected in result['outputs'].items():
        if not (path.parent / name).is_file() or file_hash(path.parent / name) != expected:
            raise ValueError(f'Completed result was altered: {path.parent / name}')
    return True


def select_candidate(suite, method, cal_q, cal_texts, gold, domains, selection_path):
    ledger, best = [], None
    for ordinal, candidate in enumerate(suite.candidates(method)):
        start = time.perf_counter()
        try:
            prepared = suite.fit(method, candidate)
            rankings, _ = prepared.rank(cal_q, cal_texts, 10)
            metrics, _ = evaluate(rankings, gold, domains)
            score = metrics['overall']['R@10']
            record = {'candidate': ordinal, 'config': candidate, 'status': 'ok',
                      'calibration_R@10': score, 'fit_and_score_seconds': time.perf_counter() - start,
                      'diagnostics': prepared.metadata}
            if best is None or score > best[0] + 1e-12:
                best = score, candidate
        except ValueError as exc:
            # Only explicit invalid mathematical configurations are skipped; dependency/OOM errors abort.
            record = {'candidate': ordinal, 'config': candidate, 'status': 'invalid', 'error': str(exc),
                      'fit_and_score_seconds': time.perf_counter() - start}
        ledger.append(record)
        write_json(selection_path, {'method': method, 'seed': suite.seed, 'ledger': ledger,
                                    'complete': False, 'selected': best[1] if best else None})
    if best is None:
        raise ValueError(f'No valid calibration candidate for {method}; see {selection_path}')
    write_json(selection_path, {'method': method, 'seed': suite.seed, 'ledger': ledger,
                                'complete': True, 'selected': best[1], 'calibration_R@10': best[0],
                                'selection_scope': 'calibration_only'})
    return best[1]


def run_evaluation(root, dataset, cal, test, args, skills, queries, devices, config_hash):
    root = Path(root)
    reports = []
    cal_texts = [dataset.queries[i]['text'] for i in cal]
    test_texts = [dataset.queries[i]['text'] for i in test]
    for seed in args.fit_seeds:
        suite = Suite(skills, queries[cal] if queries is not None else None,
                      [s['text'] for s in dataset.skills], seed, devices, args.block_size, args.k_values, args.r_values)
        for method in args.methods:
            directory = root / 'results' / f'seed-{seed}' / method
            directory.mkdir(parents=True, exist_ok=True)
            report_path = directory / 'result.json'
            if completed(report_path, config_hash):
                reports.append(read_json(report_path))
                log(f'Verified completed result: seed={seed} {method}')
                continue
            log(f'Calibration selection: seed={seed} {method}')
            selection = directory / 'selection.json'
            if selection.exists() and read_json(selection).get('complete'):
                config = read_json(selection)['selected']
            else:
                config = select_candidate(suite, method, queries[cal] if queries is not None else None,
                                          cal_texts, [dataset.gold[i] for i in cal],
                                          [dataset.domains[i] for i in cal], selection)
            start = time.perf_counter()
            prepared = suite.fit(method, config)
            prepared.metadata.update(data_hash=dataset.fingerprint,
                                     split_hash=read_json(root / 'split.json')['split_hash'], config_hash=config_hash)
            rankings, scores = prepared.rank(queries[test] if queries is not None else None, test_texts, args.top_k)
            elapsed = time.perf_counter() - start
            metrics, rows = evaluate(rankings, [dataset.gold[i] for i in test], [dataset.domains[i] for i in test])
            save_npz(directory / 'rankings.npz', skill_indices=rankings, scores=scores,
                     query_indices=test, query_ids=np.array([dataset.query_ids[i] for i in test]),
                     skill_ids=np.array(dataset.skill_ids))
            write_jsonl(directory / 'per_query.jsonl',
                        ({'query_id': dataset.query_ids[i], 'query_index': int(i), 'domain': dataset.domains[i],
                          'gold_skill_ids': [dataset.skill_ids[j] for j in sorted(dataset.gold[i])], 'metrics': row}
                         for i, row in zip(test, rows)))
            prepared.save(directory / 'artifact.npz')
            result = {'dataset': dataset.name, 'method': method, 'primary_table': method in PRIMARY_METHODS,
                      'seed': seed, 'selected': config, 'config_hash': config_hash,
                      'data_hash': dataset.fingerprint, 'split_hash': read_json(root / 'split.json')['split_hash'],
                      'calibration_R@10': read_json(selection)['calibration_R@10'],
                      'metrics': metrics, 'fit_and_test_seconds': elapsed,
                      'n_skills': len(dataset.skills), 'n_calibration': len(cal), 'n_test': len(test),
                      'debug_only': args.allow_small_dataset,
                      'outputs': {name: file_hash(directory / name) for name in
                                  ['selection.json', 'rankings.npz', 'per_query.jsonl', 'artifact.npz']}}
            write_json(report_path, result)
            reports.append(result)
            log(f'Test {method} seed={seed}: R@10={metrics["overall"]["R@10"]:.6f}')
    summarize(root, reports, dataset, test, args)


def summarize(root, reports, dataset, test, args):
    fields = ['dataset', 'method', 'seed', 'primary_table'] + METRICS + ['Avg', 'domain_balanced_R@10']
    with (root / 'summary.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in reports:
            writer.writerow({**{key: row[key] for key in fields[:4]}, **row['metrics']['overall']})
    with (root / 'selection.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['method', 'seed', 'candidate', 'config', 'status', 'calibration_R@10', 'error'])
        writer.writeheader()
        for result in reports:
            selection = read_json(root / 'results' / f'seed-{result["seed"]}' / result['method'] / 'selection.json')
            for row in selection['ledger']:
                writer.writerow({'method': result['method'], 'seed': result['seed'], 'candidate': row['candidate'],
                                 'config': json.dumps(row['config'], sort_keys=True), 'status': row['status'],
                                 'calibration_R@10': row.get('calibration_R@10'), 'error': row.get('error')})
    stability = {}
    for method in args.methods:
        rows = [r for r in reports if r['method'] == method]
        stability[method] = {metric: {'mean': float(np.mean([r['metrics']['overall'][metric] for r in rows])),
                                      'sample_std': float(np.std([r['metrics']['overall'][metric] for r in rows], ddof=1)) if len(rows) > 1 else None}
                              for metric in METRICS}
    write_json(root / 'stability.json', {'fixed_split_seed': args.split_seed, 'fit_seeds': args.fit_seeds, 'methods': stability})
    reference_seed = 42 if 42 in args.fit_seeds else args.fit_seeds[0]
    primary = [r for r in reports if r['seed'] == reference_seed and r['primary_table']]
    lines = ['# Retrieval reproduction', '', f'Dataset: {dataset.name}; DEBUG ONLY: {args.allow_small_dataset}; '
             f'seed={reference_seed}; test={len(test)}; MAP depth={min(args.top_k, len(dataset.skills))}.', '',
             '| Method | MAP | MRR@10 | R@1 | R@10 | R@50 | nDCG@10 | Avg |',
             '|---|' + '---:|' * 7]
    for row in primary:
        values = row['metrics']['overall']
        lines.append('| ' + row['method'] + ' | ' + ' | '.join(f'{values[m]*100:.2f}' for m in METRICS + ['Avg']) + ' |')
    (root / 'main_table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    tex = ['% Generated solely from this run; metrics in percent', r'\begin{tabular}{lrrrrrrr}',
           r'Method & MAP & MRR@10 & R@1 & R@10 & R@50 & nDCG@10 & Avg \\', r'\hline']
    for row in primary:
        v = row['metrics']['overall']
        tex.append(row['method'].replace('_', r'\_') + ' & ' + ' & '.join(f'{v[m]*100:.2f}' for m in METRICS + ['Avg']) + r' \\')
    tex.append(r'\end{tabular}')
    (root / 'main_table.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')
    paired = {}
    current = [r for r in reports if r['seed'] == reference_seed]
    if any(r['method'] == 'skillcrop' for r in current):
        baselines = [r for r in current if r['method'] != 'skillcrop' and r['primary_table']]
        if baselines:
            strongest = max(baselines, key=lambda r: r['calibration_R@10'])['method']
            comparisons = list(dict.fromkeys(m for m in ['raw_dense', 'centering', strongest] if m in args.methods))
            def contributions(method):
                path = root / 'results' / f'seed-{reference_seed}' / method / 'per_query.jsonl'
                return [r['metrics']['R@10'] for r in read_jsonl(path)]
            for baseline in comparisons:
                paired[baseline] = bootstrap_difference(contributions('skillcrop'), contributions(baseline), args.bootstrap_resamples)
            write_json(root / 'paired_bootstrap.json', {'metric': 'R@10', 'strongest_baseline_selected_on': 'calibration',
                                                       'strongest_baseline': strongest, 'comparisons': paired})
    expected = len(args.methods) * len(args.fit_seeds)
    if len(reports) != expected or any(r['n_test'] != len(test) for r in reports):
        raise ValueError('Incomplete result matrix')
    write_json(root / 'verification.json', {'status': 'DEBUG_COMPLETE' if args.allow_small_dataset else 'RETRIEVAL_COMPLETE',
                                           'dataset': dataset.name, 'method_seed_cells': len(reports),
                                           'n_skills': len(dataset.skills), 'n_calibration': len(dataset.queries)-len(test),
                                           'n_test': len(test), 'same_split_all_methods': len({r['split_hash'] for r in reports}) == 1,
                                           'created_utc': now()})


def run_retrieval(dataset, argv=None):
    cli_args = list(sys.argv[1:] if argv is None else argv)
    args = parser(dataset).parse_args(argv)
    if args.max_length is not None:
        if '--skill-max-length' in cli_args or '--query-max-length' in cli_args:
            raise ValueError('--max-length cannot be combined with per-kind length options')
        args.skill_max_length = args.query_max_length = args.max_length
    if args.num_gpus < 0 or any(seed < 0 or seed >= 2**32 for seed in [args.split_seed] + args.fit_seeds):
        raise ValueError('GPU count must be nonnegative; seeds must be in [0, 2**32)')
    if any(x < 1 for x in args.k_values + args.r_values) or min(args.batch_size, args.skill_max_length,
                                                            args.query_max_length, args.dimension, args.top_k, args.block_size, args.cpu_threads,
                                                            args.bootstrap_resamples) < 1:
        raise ValueError('Ranks, sizes, thread counts and bootstrap count must be positive')
    if len(args.methods) != len(set(args.methods)):
        raise ValueError('Repeated method names')
    if not args.allow_small_dataset and (args.dimension != 1024 or args.top_k != 1000):
        raise ValueError('Benchmark runs require dimension=1024 and top-k=1000; use --allow-small-dataset for debug only')
    for variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        os.environ[variable] = str(args.cpu_threads)
    data = load_dataset(dataset, args.data_root.resolve(), args.allow_small_dataset)
    cal, test, split = make_split(data, args.calibration_ratio, args.split_seed)
    config = scientific_config(dataset, args, data.fingerprint, split['split_hash'])
    root = args.run_dir.resolve()
    initialize(root, config, args.resume)
    with run_lock(root):
        try:
            if not (root / 'data.json').exists():
                save_normalized(data, root, split)
            elif read_json(root / 'split.json') != split:
                raise ValueError('Stored split manifest changed')
            save_environment(root)
            log(f'{dataset}: skills={len(data.skills)}, calibration={len(cal)}, test={len(test)}')
            if args.stage == 'prepare':
                write_json(root / 'status.json', {'status': 'PREPARED', 'created_utc': now()})
                return
            needs_dense = any(m not in {'tfidf', 'bm25'} for m in args.methods)
            devices = ()
            if args.stage in {'all', 'encode'} and needs_dense:
                if args.model_path is None:
                    raise ValueError('--model-path is required for fresh embedding generation')
                devices = selected_devices(args.num_gpus, args.gpu_ids)
                encode(root, data, args, devices)
            if args.stage == 'encode':
                write_json(root / 'status.json', {'status': 'ENCODED' if needs_dense else 'NO_EMBEDDINGS_REQUIRED', 'created_utc': now()})
                return
            skills, queries = load_embeddings(root, data, args) if needs_dense else (None, None)
            execution = {'config_hash': digest(config), 'encoding': read_json(root / 'encoding.json')
                         if needs_dense else None}
            execution['numeric_packages'] = {k: v for k, v in environment()['packages'].items()
                                              if k in {'numpy', 'scipy', 'scikit-learn'}}
            # Hardware timing fields are excluded; bind all results to the actual model/vectors.
            if needs_dense:
                execution['encoding'] = {k: execution['encoding'][k] for k in ['contract', 'embeddings_sha256']}
            execution_path = root / 'execution.json'
            if execution_path.exists() and read_json(execution_path) != execution:
                raise ValueError('Model/embedding execution fingerprint changed within this run')
            write_json(execution_path, execution)
            search_devices = selected_devices(args.num_gpus, args.gpu_ids) if args.search_device == 'cuda' else ()
            if args.search_device == 'cuda' and not search_devices:
                raise ValueError('CUDA search requires --num-gpus >= 1')
            profile = {'created_utc': now(), 'num_gpus': args.num_gpus, 'gpu_ids': args.gpu_ids,
                       'search_device': args.search_device, 'batch_size': args.batch_size, 'environment': environment()}
            with (root / 'profiles.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(profile) + '\n')
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=args.cpu_threads):
                run_evaluation(root, data, cal, test, args, skills, queries, search_devices, digest(execution))
            write_json(root / 'status.json', {'status': 'COMPLETE', 'created_utc': now()})
        except Exception as exc:
            write_json(root / 'status.json', {'status': 'FAILED', 'error': f'{type(exc).__name__}: {exc}',
                                             'traceback': traceback.format_exc(), 'created_utc': now()})
            raise


def main(argv=None):
    # All models and benchmark inputs are local; vLLM only serves loopback requests.
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      HF_HUB_DISABLE_TELEMETRY='1', VLLM_NO_USAGE_STATS='1', TOKENIZERS_PARALLELISM='false')
    run_retrieval('sra_bench', argv)


if __name__ == '__main__':
    main()
