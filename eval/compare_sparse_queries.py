"""Paired R100 evaluation of original vs English BM25 queries (no answer generation)."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval.checkpoints import experiment_identity, prepare_run
from eval.datasets import read_jsonl, write_jsonl
from eval.run_rebuild import MODEL_CONFIG, CachedClient
from local_env import load_local_env
from pipeline.stages import structured_completion
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher
from retrieval.query import SPARSE_QUERY_INSTRUCTION, english_sparse_query
from retrieval.sparse_index import search_sparse


def translate_query(query, client):
    def validate(value):
        return {'sparse_query_en': english_sparse_query(query, value.get('sparse_query_en'))}
    prompt = SPARSE_QUERY_INSTRUCTION + '\nReturn ONLY JSON with sparse_query_en.\nQuery: ' + query
    value, _ = structured_completion(client, 'SparseQuery', prompt, validate)
    return value['sparse_query_en']


def summarize(rows):
    modes = sorted({key for row in rows for key in row.get('rankings', {})})
    valid = [row for row in rows if row['status'] == 'ok']
    metrics = {}
    for mode in modes:
        metrics[mode] = {
            f'hit@{k}': sum(bool(set(row['gold']) & set(row['rankings'][mode][:k])) for row in valid) / len(rows)
            for k in (5, 20)
        }
    losses = sum(bool(set(r['gold']) & set(r['rankings']['dense'][:5]))
                 and not set(r['gold']) & set(r['rankings']['hybrid_en'][:5]) for r in valid)
    gains = sum(not set(r['gold']) & set(r['rankings']['dense'][:5])
                and bool(set(r['gold']) & set(r['rankings']['hybrid_en'][:5])) for r in valid)
    return {'requested': len(rows), 'completed': len(valid), 'failed': len(rows)-len(valid),
            'failure_policy': 'failed queries count as misses; inspect per_sample.jsonl',
            'metrics': metrics, 'hybrid_en_losses_vs_dense': losses, 'hybrid_en_gains_vs_dense': gains}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, default=100)
    args = parser.parse_args()
    if not 1 <= args.limit <= 100 or args.workers < 1:
        parser.error('limit must be 1..100 and workers must be positive')
    load_local_env()
    config = RetrievalConfig(device=args.device, cache_dir=Path('.cache/models'), batch_size=8)
    identity = experiment_identity(config, {**MODEL_CONFIG, 'protocol': 'paired-sparse-query-v1', 'limit': args.limit})
    prepare_run(args.output_dir, identity)
    rows = read_jsonl(Path('eval/data/R.jsonl'))[:args.limit]

    def translate(row):
        client = CachedClient(args.output_dir / 'calls' / row['id'])
        try:
            query_en = translate_query(row['query'], client)
            return {**row, 'sparse_query_en': query_en, 'status': 'ok',
                    'translation_input_tokens': client.input_tokens,
                    'translation_output_tokens': client.output_tokens}
        except Exception as exc:  # noqa: BLE001 - persist per-query failures without hiding them
            return {**row, 'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        translated = list(pool.map(translate, rows))
    write_jsonl(args.output_dir / 'queries.jsonl', translated)
    print(f"Translations: {sum(r['status']=='ok' for r in translated)}/{len(rows)}", flush=True)
    searcher = HybridSearcher(config)
    predictions = []
    checkpoints = args.output_dir / 'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    for row in translated:
        path = checkpoints / f"{row['id']}.json"
        if path.exists():
            result = json.loads(path.read_text())
        else:
            result = {'id': row['id'], 'query': row['query'], 'gold': row['ground_truth_chunk_ids'],
                      'sparse_query_en': row.get('sparse_query_en'), 'status': row['status']}
            try:
                if row['status'] != 'ok':
                    raise ValueError(row['error'])
                q, en = row['query'], row['sparse_query_en']
                dense = searcher.candidates(q, mode='dense')
                original = searcher.candidates(q)
                english = searcher.candidates(q, sparse_query=en)
                ranked = {
                    'bm25_original': [cid for cid, _ in search_sparse(q, 20, config=config)],
                    'bm25_en': [cid for cid, _ in search_sparse(en, 20, config=config)],
                    'dense': [h['chunk_id'] for h in dense],
                    'hybrid_original': [h['chunk_id'] for h in original],
                    'hybrid_en': [h['chunk_id'] for h in english],
                }
                for mode, candidates in [('dense', dense), ('hybrid_original', original), ('hybrid_en', english)]:
                    ranked[mode + '_rerank'] = [h['chunk_id'] for h in searcher.rerank_candidates(q, candidates, 20)]
                result['rankings'] = ranked
            except Exception as exc:  # noqa: BLE001 - persist per-query failures without hiding them
                result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            if result['status'] == 'ok':
                pending = path.with_suffix('.tmp')
                pending.write_text(json.dumps(result, ensure_ascii=False))
                pending.replace(path)
        predictions.append(result)
        if len(predictions) % 5 == 0 or len(predictions) == len(rows):
            print(f"Retrieval: {len(predictions)}/{len(rows)}", flush=True)
    write_jsonl(args.output_dir / 'per_sample.jsonl', predictions)
    summary = {**summarize(predictions), 'experiment_id': identity,
               'translation_input_tokens': sum(r.get('translation_input_tokens', 0) for r in translated),
               'translation_output_tokens': sum(r.get('translation_output_tokens', 0) for r in translated)}
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
