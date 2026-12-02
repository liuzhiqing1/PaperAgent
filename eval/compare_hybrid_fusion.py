"""Tune RRF on development papers, then compare retrieval on disjoint papers.

Reuse a completed compare_sparse_queries run to freeze English queries. No LLM
calls are made. Dense and sparse retrieval and cross-encoder scoring run locally.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time

from eval.checkpoints import experiment_identity, fingerprint, prepare_run
from eval.datasets import read_jsonl, write_jsonl
from retrieval.config import PROJECT_ROOT, RetrievalConfig
from retrieval.fuse import reciprocal_rank_fusion
from retrieval.hybrid_search import HybridSearcher
from retrieval.model_versions import MODEL_REVISIONS
from retrieval.rerank import rerank
from retrieval.sparse_index import search_sparse

SEED = 20261117
RRF_CANDIDATES = (5, 10, 60)


def read_source(path):
    """Accept either the public frozen report or a completed local query run."""
    if path.is_dir():
        return read_jsonl(path / 'per_sample.jsonl')
    return json.loads(path.read_text())['cases']['retrieval']


def paper_split(rows, seed=SEED):
    papers = sorted({cid.split(':')[0] for row in rows for cid in row['gold']})
    random.Random(seed).shuffle(papers)
    development = set(papers[:len(papers) // 2])
    assignments = {}
    for row in rows:
        source_papers = {cid.split(':')[0] for cid in row['gold']}
        if len(source_papers) != 1:
            raise ValueError('Paper-disjoint split requires one gold paper per query')
        assignments[row['id']] = 'development' if source_papers <= development else 'validation'
    return assignments


def hit(row, ranking, k=5):
    return bool(set(row['gold']).intersection(ranking[:k]))


def tune(rows, assignments):
    development = [row for row in rows if assignments[row['id']] == 'development']
    trials = []
    for k in RRF_CANDIDATES:
        correct = sum(hit(row, [cid for cid, _ in reciprocal_rank_fusion(
            [row['rankings']['dense'], row['rankings']['bm25_en']], k=k)]) for row in development)
        trials.append({'rrf_k': k, 'hits_at_5': correct, 'queries': len(development)})
    # Prefer the smaller departure from the old constant if development scores tie.
    best = max(trials, key=lambda trial: (trial['hits_at_5'], trial['rrf_k']))
    return {'selected_rrf_k': best['rrf_k'], 'trials': trials,
            'selection_metric': 'development Recall@5; validation labels excluded from parameter selection'}


def summarize(rows):
    modes = tuple(rows[0]['rankings'])
    result = {}
    for group in ('all', 'development', 'validation'):
        subset = rows if group == 'all' else [row for row in rows if row['split'] == group]
        metrics = {}
        for mode in modes:
            metrics[mode] = {f'recall@{k}': sum(hit(row, row['rankings'][mode], k) for row in subset) / len(subset)
                             for k in (1, 5, 20)}
            metrics[mode]['candidate_recall'] = sum(bool(set(row['gold']).intersection(row['rankings'][mode]))
                                                      for row in subset) / len(subset)
            metrics[mode]['mean_candidates'] = sum(len(row['rankings'][mode]) for row in subset) / len(subset)
        gains = [r['id'] for r in subset if hit(r, r['rankings']['hybrid']) and not hit(r, r['rankings']['dense'])]
        losses = [r['id'] for r in subset if hit(r, r['rankings']['dense']) and not hit(r, r['rankings']['hybrid'])]
        result[group] = {'queries': len(subset), 'metrics': metrics,
                         'hybrid_gains_vs_dense': gains, 'hybrid_losses_vs_dense': losses}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', '--source-run', dest='source', type=Path, required=True,
                        help='Public component report JSON or completed compare_sparse_queries directory')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--component-report', type=Path,
                        help='Append this dated experiment to an existing public component report')
    args = parser.parse_args()
    source = read_source(args.source)
    annotations = read_jsonl(PROJECT_ROOT / 'eval/data/R.jsonl')
    expected = {row['id']: (row['query'], row['ground_truth_chunk_ids']) for row in annotations}
    if len(source) != len(expected) or {row['id'] for row in source} != set(expected):
        raise ValueError('Source run must contain exactly the current R dataset')
    for row in source:
        if row['status'] != 'ok' or (row['query'], row['gold']) != expected[row['id']] or not row['sparse_query_en']:
            raise ValueError(f'Source query/evidence does not match: {row["id"]}')
        if len(row['gold']) != 1:
            raise ValueError('This benchmark requires one gold chunk per query so Hit@K equals Recall@K')
    assignments = paper_split(source)
    selection = tune(source, assignments)
    config = RetrievalConfig(device=args.device, cache_dir=Path('.cache/models'), batch_size=8)
    if config.rrf_k != selection['selected_rrf_k']:
        raise ValueError(f'Runtime rrf_k={config.rrf_k} differs from development selection {selection["selected_rrf_k"]}')
    if config.rerank_top_n < config.dense_top_k + config.sparse_top_k:
        raise ValueError('Optimized candidate budget must retain the two-channel union')
    legacy_config = replace(config, rrf_k=60, rerank_top_n=20)
    wide_config = replace(config, dense_top_k=40, rerank_top_n=40)
    plan = {'created_at': datetime.now(timezone.utc).isoformat(), 'seed': SEED,
            'source_run': args.source.name, 'source_sha256': fingerprint(source),
            'assignments': assignments, **selection, 'config': config.to_dict(),
            'legacy_config': legacy_config.to_dict(), 'model_revisions': MODEL_REVISIONS,
            'candidate_budget_reason': 'Keep the union of dense top20 and BM25 top20 until cross-encoder scoring.',
            'protocol': 'Frozen original/English queries; local dense/BM25 retrieval; common cross-encoder scores for candidate-set comparisons.',
            'scope': 'R100 has been used in earlier development. This split excludes validation papers from this parameter search, not from all prior project development.'}
    identity = experiment_identity(config, {'protocol': 'hybrid-fusion-v1', 'source_sha256': plan['source_sha256'],
                                            'seed': SEED, 'rrf_candidates': RRF_CANDIDATES})
    prepare_run(args.output_dir, identity)
    plan['experiment_id'] = identity
    plan_path = args.output_dir / 'plan.json'
    if not plan_path.exists():
        plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
    else:
        plan = json.loads(plan_path.read_text())
    print(json.dumps(selection, ensure_ascii=False), flush=True)
    searcher, legacy, wide = HybridSearcher(config), HybridSearcher(legacy_config), HybridSearcher(wide_config)
    checkpoints = args.output_dir / 'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    rows = []
    for row in source:
        path = checkpoints / f'{row["id"]}.json'
        if path.exists():
            record = json.loads(path.read_text())
        else:
            started = time.monotonic()
            q, en = row['query'], row['sparse_query_en']
            dense = searcher.candidates(q, mode='dense')
            old = legacy.candidates(q, sparse_query=en)
            new = searcher.candidates(q, sparse_query=en)
            dense_wide = wide.candidates(q, mode='dense')
            sparse_ids = [cid for cid, _ in search_sparse(en, config.sparse_top_k, config=config)]
            if [x['chunk_id'] for x in dense] != row['rankings']['dense'] or sparse_ids != row['rankings']['bm25_en']:
                raise ValueError(f'Retrieval channels changed since the frozen source run: {row["id"]}')
            candidates = {'dense': dense, 'dense_40': dense_wide, 'legacy_hybrid': old,
                          'fusion_only': new[:20], 'hybrid': new}
            union = {item['chunk_id']: item for items in candidates.values() for item in items}
            # Cross-encoder scores depend on the query/passage pair, not RRF rank.
            # Score each pair once, then rank each actual candidate set separately.
            scores = dict(rerank(q, [(cid, item['text']) for cid, item in union.items()], len(union),
                                 model_name=config.reranker_model, device=config.device, cache_dir=config.cache_dir))
            rankings = {}
            for mode, items in candidates.items():
                ids = [item['chunk_id'] for item in items]
                rankings[mode] = ids
                rankings[mode + '_rerank'] = sorted(ids, key=lambda cid: (-scores[cid], cid))
            record = {'id': row['id'], 'query': q, 'sparse_query_en': en, 'gold': row['gold'],
                      'split': assignments[row['id']], 'rankings': rankings,
                      'rerank_scores': scores, 'elapsed_seconds': time.monotonic() - started}
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(record, ensure_ascii=False))
            temporary.replace(path)
        rows.append(record)
        if len(rows) % 10 == 0:
            print(f'Retrieval: {len(rows)}/{len(source)}', flush=True)
    report = {'plan': plan, 'groups': summarize(rows)}
    write_jsonl(args.output_dir / 'per_sample.jsonl', rows)
    (args.output_dir / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    if args.component_report:
        component = json.loads(args.component_report.read_text())
        component['retrieval_optimization'] = {**report, 'cases': rows}
        args.component_report.write_text(json.dumps(component, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report['groups'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
