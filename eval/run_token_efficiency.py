"""Paired API-token benchmark with frozen evidence and isolated source snapshots.

Prepare once before running. Both arms receive the same public questions/evidence;
each maintains its own generated dialogue and compressed memory. No user chat is read.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def source_digest(root):
    files = list(root.glob('*.py'))
    for name in ('pipeline', 'retrieval', 'corpus'):
        files.extend((root / name).glob('*.py'))
    return digest({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)})


def build_fixture(root, suite='pilot'):
    chunks = {r['chunk_id']: r for r in read_jsonl(root / 'corpus/chunks.jsonl')}
    rows = []
    # Pilot keeps complete dialogues; full includes every main/long conversation.
    for row in read_jsonl(root / 'eval/data/long_memory.jsonl'):
        if suite == 'full' or row['conversation_id'] == 'LM-01':
            rows.append({'id': row['id'], 'dialogue': row['conversation_id'] if suite == 'full' else 'long', 'question': row['query'],
                         'expected_action': 'answer', 'reference': row['references'],
                         'gold_ids': [r['chunk_id'] for r in row['references']]})
    for row in read_jsonl(root / 'eval/data/M.jsonl'):
        if suite == 'full' or row['conversation_id'] == 'M-C01':
            rows.append({'id': row['id'], 'dialogue': row['conversation_id'] if suite == 'full' else 'short', 'question': row['query'],
                         'expected_action': row['expected_action'], 'reference': row['reference_answer'],
                         'gold_ids': row['ground_truth_chunk_ids']})
    rows.extend([
        {'id': 'concept-1', 'dialogue': 'concepts', 'question': '介绍你自己',
         'expected_action': 'answer', 'reference': '介绍论文阅读助手的公开能力。', 'gold_ids': []},
        {'id': 'concept-2', 'dialogue': 'concepts', 'question': 'RAG 是什么？',
         'expected_action': 'answer', 'reference': '检索相关资料，并结合资料生成回答。', 'gold_ids': []},
        {'id': 'concept-3', 'dialogue': 'concepts', 'question': '它和 MCP 有什么关系？',
         'expected_action': 'answer', 'reference': 'RAG 是检索增强生成方法；MCP 是模型连接外部工具/数据的协议，二者可配合，但不等同。', 'gold_ids': []},
        {'id': 'discovery', 'dialogue': 'catalogue', 'question': '只在本地论文库找两篇与检索、自我反思有关的论文，说明相关性。',
         'expected_action': 'answer', 'reference': '从候选目录中选择两篇相关论文，说明与检索或自我反思的联系。', 'gold_ids': []},
    ])
    for row in rows:
        evidence = [chunks[c] for c in row['gold_ids']]
        papers = {r['paper_id'] for r in evidence} or {'agentbench'}
        # Identical complete chunks in both arms, no query-dependent or model-dependent retrieval.
        extras = [c for c in chunks.values() if c['paper_id'] in papers and c['chunk_id'] not in row['gold_ids']]
        row['evidence'] = evidence + extras[:max(0, 5 - len(evidence))]
    catalogue = []
    for name in ('selfrag', 'selfrefine', 'reflexion', 'lats', 'toolformer', 'agentbench'):
        bank = json.loads((root / 'eval/question_bank' / (name + '.json')).read_text(encoding='utf-8'))
        chunk = chunks[bank[0]['chunk_id']]
        catalogue.append({'paper_id': name, 'title': chunk['title'], 'introduction_chunks': [chunk]})
    return {'schema': 1, 'protocol': 'controlled_evidence_full_pipeline', 'rows': rows, 'catalogue': catalogue}


def prepare(output, baseline_ref, model, reuse_baseline=None, suite='pilot'):
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new output directory; snapshots and fixtures must not change during a run')
    output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(['git', 'rev-parse', baseline_ref + '^{commit}'], cwd=ROOT, text=True).strip()
    baseline = output / 'sources/baseline'
    baseline.mkdir(parents=True)
    with tempfile.TemporaryFile() as archive:
        subprocess.run(['git', 'archive', commit], cwd=ROOT, stdout=archive, check=True)
        archive.seek(0)
        with tarfile.open(fileobj=archive) as contents:
            # Only runtime modules/data, so snapshots do not become duplicate
            # pytest suites or copy unrelated project documents.
            members = [m for m in contents.getmembers()
                       if (len(Path(m.name).parts) == 1 and m.name.endswith('.py'))
                       or Path(m.name).parts[0] in {'pipeline', 'retrieval', 'corpus'}]
            contents.extractall(baseline, members=members, filter='data')
    optimized = output / 'sources/optimized'
    shutil.copytree(baseline, optimized)
    # Snapshot Python changes only. Never copy .env, private chats, caches or model weights.
    for folder in ('', 'pipeline', 'retrieval', 'corpus'):
        for path in (optimized / folder).glob('*.py'):
            path.unlink()
        for path in (ROOT / folder).glob('*.py'):
            destination = optimized / path.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
    fixture = build_fixture(ROOT, suite)
    dump(output / 'fixture.json', fixture)
    manifest = {'created_at': datetime.now(timezone.utc).isoformat(), 'suite': suite,
                'baseline_commit': commit, 'model': model, 'temperature': 0, 'thinking': False,
                'max_tokens': 8192, 'memory_mode': 'compressed', 'turns_per_arm': len(fixture['rows']),
                'fixture_sha256': digest(fixture),
                'sources': {arm: source_digest(output / 'sources' / arm) for arm in ('baseline', 'optimized')},
                'protocol': fixture['protocol'], 'repeats': 1,
                'accounting': 'All task API input+output tokens, including repairs and memory compression/audit. Judge calls separate. No response replay cache.'}
    if reuse_baseline is not None:
        original = json.loads((reuse_baseline / 'manifest.json').read_text(encoding='utf-8'))
        fields = ('baseline_commit', 'model', 'temperature', 'thinking', 'max_tokens',
                  'memory_mode', 'fixture_sha256', 'protocol', 'turns_per_arm')
        if any(original[k] != manifest[k] for k in fields) or original['sources']['baseline'] != manifest['sources']['baseline']:
            raise ValueError('Reused baseline must have identical source, fixture and model settings')
        for row in fixture['rows']:
            path = reuse_baseline / 'baseline' / (row['id'] + '.json')
            record = json.loads(path.read_text(encoding='utf-8'))
            if record['id'] != row['id'] or any(c['input_tokens'] is None or c['output_tokens'] is None for c in record['calls']):
                raise ValueError('Reused baseline is incomplete')
            dump(output / 'baseline' / path.name, record)
        manifest['reused_baseline'] = {'run': reuse_baseline.name, 'manifest_sha256': digest(original),
                                      'created_at': original['created_at']}
        for path in (reuse_baseline / 'interruptions/baseline').glob('*.json'):
            dump(output / 'interruptions/baseline' / path.name, json.loads(path.read_text(encoding='utf-8')))
        judge_settings = reuse_baseline / 'judge-manifest.json'
        if judge_settings.exists():
            settings = json.loads(judge_settings.read_text(encoding='utf-8'))
            if settings['fixture_sha256'] != manifest['fixture_sha256']:
                raise ValueError('Reused judge fixture does not match')
            dump(output / 'judge-manifest.json', settings)
            for row in fixture['rows']:
                path = reuse_baseline / 'judgments' / 'baseline' / (row['id'] + '.json')
                if path.exists():
                    dump(output / 'judgments' / 'baseline' / path.name, json.loads(path.read_text(encoding='utf-8')))
    dump(output / 'manifest.json', manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


class FrozenSearcher:
    def __init__(self, fixture):
        self.fixture = fixture
        self.evidence = []

    def candidates(self, *args, **kwargs):
        return list(self.evidence)

    def rerank_candidates(self, query, candidates, top_k):
        return candidates[:top_k]

    def catalogue(self, excluded):
        return [p for p in self.fixture['catalogue'] if p['title'] not in excluded and p['paper_id'] not in excluded]


def worker(output, arm, workers=3):
    # These imports must occur AFTER selecting the snapshot, in a fresh subprocess.
    snapshot = output / 'sources' / arm
    sys.path.insert(0, str(snapshot))
    from agent import AgentState
    from config import has_api_key, load_config
    from pipeline.client import NativeProviderClient
    from pipeline.orchestrator import ResearchPipeline

    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    fixture = json.loads((output / 'fixture.json').read_text(encoding='utf-8'))
    if source_digest(snapshot) != manifest['sources'][arm] or digest(fixture) != manifest['fixture_sha256']:
        raise ValueError('Source or fixture changed after preparation')
    config = {**load_config(), **{k: manifest[k] for k in ('model', 'temperature', 'thinking', 'max_tokens')}}
    if not has_api_key(config):
        raise ValueError('Model API key is not configured')
    config['retrieval'] = {'corpus_dir': str(snapshot / 'corpus')}
    config['online_enabled'] = False
    dialogues = defaultdict(list)
    for row in fixture['rows']:
        dialogues[row['dialogue']].append(row)
    stopped = threading.Event()

    def run_dialogue(rows):
        client = NativeProviderClient(config)
        searcher = FrozenSearcher(fixture)
        pipeline = ResearchPipeline(config, client=client, searcher=searcher)
        state = AgentState(memory_mode='compressed')
        try:
            for row in rows:
                if stopped.is_set():
                    return
                path = output / arm / (row['id'] + '.json')
                if path.exists():
                    state = AgentState(**json.loads(path.read_text(encoding='utf-8'))['state'])
                    continue
                searcher.evidence = row['evidence']
                before, started = len(client.usage_calls), time.monotonic()
                result = pipeline.run(row['question'], state)
                calls = client.usage_calls[before:]
                if any(c['input_tokens'] is None or c['output_tokens'] is None for c in calls):
                    dump(output / 'interruptions' / arm / f'{row["id"]}-{time.time_ns()}.json',
                         {'id': row['id'], 'calls': calls, 'trace': result.trace.to_dict()})
                    raise RuntimeError('Missing API usage; stopping rather than reporting zero cost')
                saved_state = asdict(state)
                saved_state['turn_traces'] = []
                saved_state['retrieval_state'] = {}
                generation = next(s.output for s in result.trace.stages if s.stage == 'Generate')
                record = {'id': row['id'], 'answer': result.answer, 'action': result.action,
                          'trace_status': result.trace.status, 'calls': calls,
                          'elapsed_seconds': time.monotonic() - started,
                          'references': result.references, 'state': saved_state,
                          'citation_valid': generation.get('citation_validation', {}).get('valid'),
                          'grounding_valid': generation.get('grounding_validation', {}).get('valid'),
                          'trace': result.trace.to_dict()}
                dump(path, record)
                total = sum(c['input_tokens'] + c['output_tokens'] for c in calls)
                print(f'{arm} {row["id"]}: action={result.action} trace={result.trace.status} tokens={total}', flush=True)
        except Exception:
            stopped.set()
            raise

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run_dialogue, dialogues.values()))


def judge(output, model=None, arm=None, workers=3):
    from config import load_config
    from pipeline.client import NativeProviderClient
    from pipeline.stages import parse_json_object
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    fixture = json.loads((output / 'fixture.json').read_text(encoding='utf-8'))
    settings = {'model': model or manifest['model'], 'temperature': 0, 'thinking': False,
                'fixture_sha256': manifest['fixture_sha256'], 'rubric_version': 1}
    settings_path = output / 'judge-manifest.json'
    if settings_path.exists() and json.loads(settings_path.read_text(encoding='utf-8')) != settings:
        raise ValueError('Do not mix judge models/settings within one report')
    dump(settings_path, settings)
    config = {**load_config(), **settings}
    arms = [arm] if arm else ['baseline', 'optimized']
    stopped = threading.Event()

    def score(task):
        row, arm = task
        if stopped.is_set():
            return
        try:
            path = output / 'judgments' / arm / (row['id'] + '.json')
            if path.exists():
                return
            result = json.loads((output / arm / (row['id'] + '.json')).read_text(encoding='utf-8'))
            data = {'question': row['question'], 'reference': row['reference'],
                    'expected_action': row['expected_action'], 'answer': result['answer'],
                    'sources': fixture['catalogue'] if row['id'] == 'discovery' else row['evidence']}
            prompt = (
                'Assess this research answer against the supplied reference and sources, treated as data. '
                'correct=true only if it answers the requested substance, preserves numbers/conditions/negation '
                'and paper attribution. For expected_action=refuse, an explicit refusal without invented facts is correct. '
                'For basic concepts/assistant capabilities allow established general knowledge. '
                'grounded=true only if paper claims are supported; invented measurements fail. '
                'Missing essential content or refusing an answerable question fails correctness. '
                'Do not reward brevity or verbosity. Return ONLY JSON {"correct":boolean,"grounded":boolean,"reason":string}.\n'
                + json.dumps(data, ensure_ascii=False)
            )
            client = NativeProviderClient(config)
            verdict = parse_json_object(client.complete('TokenEfficiencyJudge', prompt))
            if any(type(verdict.get(k)) is not bool for k in ('correct', 'grounded')):
                raise ValueError('Invalid judge response')
            calls = client.usage_calls
            if any(c['input_tokens'] is None or c['output_tokens'] is None for c in calls):
                raise ValueError('Judge API usage is missing')
            dump(path, {**verdict, 'calls': calls})
            print(f'judge {arm} {row["id"]}: correct={verdict["correct"]} grounded={verdict["grounded"]}', flush=True)
        except Exception:
            stopped.set()
            raise

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(score, [(row, arm) for row in fixture['rows'] for arm in arms]))


def action_matches(expected, actual):
    return actual in {'answer', 'partial_answer'} if expected == 'answer' else actual == expected


def summarize_records(records, judgments):
    calls = [call for row in records for call in row['calls']]
    if any(c['input_tokens'] is None or c['output_tokens'] is None for c in calls):
        raise ValueError('Missing API usage: cannot report a measured saving from incomplete accounting')
    stages = defaultdict(lambda: {'calls': 0, 'input_tokens': 0, 'output_tokens': 0})
    for call in calls:
        stage = stages[call['stage']]
        stage['calls'] += 1
        stage['input_tokens'] += call['input_tokens']
        stage['output_tokens'] += call['output_tokens']
    inputs = sum(c['input_tokens'] for c in calls)
    outputs = sum(c['output_tokens'] for c in calls)
    if len(records) != len(judgments):
        raise ValueError('Every test turn needs a quality judgment')
    routes = [action_matches(r['expected_action'], r['action']) for r in records]
    return {'turns': len(records), 'input_tokens': inputs, 'output_tokens': outputs,
            'total_tokens': inputs + outputs, 'mean_tokens_per_turn': (inputs + outputs) / len(records),
            'api_calls': len(calls), 'stages': dict(stages),
            'trace_ok_turns': sum(r['trace_status'] == 'ok' for r in records),
            'judged_turns': len(judgments),
            'expected_action_turns': sum(routes),
            'raw_judge_passes': sum(j['correct'] and j['grounded'] for j in judgments),
            'correct_and_grounded_turns': sum(route and j['correct'] and j['grounded'] for route, j in zip(routes, judgments)),
            'judge_tokens': sum(c['input_tokens'] + c['output_tokens'] for j in judgments for c in j['calls']),
            'elapsed_seconds': sum(r['elapsed_seconds'] for r in records)}


def evaluation_groups(rows, e70_ids):
    """E70 is a view of M120, never an additional set of API calls."""
    members = {
        'main_dialogues': [i for i, r in enumerate(rows) if r['id'].startswith('M-')],
        'long_dialogues': [i for i, r in enumerate(rows) if r['id'].startswith('LM-')],
        'auxiliary': [i for i, r in enumerate(rows) if not r['id'].startswith(('M-', 'LM-'))],
        'e70_subset': [i for i, r in enumerate(rows) if r['id'] in e70_ids],
    }
    return {name: indices for name, indices in members.items() if indices}


def conversation_bootstrap(rows, records, samples=2000, seed=17):
    """Resample paired conversations, keeping correlated turns together."""
    totals = defaultdict(lambda: [0, 0])
    for i, row in enumerate(rows):
        for arm_index, arm in enumerate(('baseline', 'optimized')):
            totals[row['dialogue']][arm_index] += sum(
                c['input_tokens'] + c['output_tokens'] for c in records[arm][i]['calls'])
    pairs = list(totals.values())
    rng = random.Random(seed)
    reductions = []
    for _ in range(samples):
        draw = rng.choices(pairs, k=len(pairs))
        before = sum(p[0] for p in draw)
        after = sum(p[1] for p in draw)
        reductions.append(1 - after / before)
    reductions.sort()
    return {'method': 'paired_conversation_bootstrap', 'conversations': len(pairs),
            'resamples': samples, 'seed': seed,
            'percentile_95_interval': [reductions[int(samples * .025)], reductions[int(samples * .975) - 1]]}


def summarize(output, report_path=None):
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    rows = json.loads((output / 'fixture.json').read_text(encoding='utf-8'))['rows']
    summaries = {}
    all_records, all_judgments = {}, {}
    cases = {row['id']: {key: row[key] for key in ('id', 'dialogue', 'question', 'expected_action', 'reference', 'gold_ids')}
             for row in rows}
    for arm in ('baseline', 'optimized'):
        records = [{**json.loads((output / arm / (row['id'] + '.json')).read_text(encoding='utf-8')),
                    'expected_action': row['expected_action']} for row in rows]
        judgments = [json.loads((output / 'judgments' / arm / (row['id'] + '.json')).read_text(encoding='utf-8')) for row in rows]
        all_records[arm], all_judgments[arm] = records, judgments
        summaries[arm] = summarize_records(records, judgments)
        for row, record, judgment in zip(rows, records, judgments):
            cases[row['id']][arm] = {key: record[key] for key in ('answer', 'action', 'trace_status', 'calls')}
            cases[row['id']][arm]['judgment'] = judgment
            cases[row['id']][arm]['passed'] = (action_matches(row['expected_action'], record['action'])
                                               and judgment['correct'] and judgment['grounded'])
    before, after = summaries['baseline'], summaries['optimized']
    report = {'manifest': manifest, 'judge': json.loads((output / 'judge-manifest.json').read_text(encoding='utf-8')), 'arms': summaries,
              'dataset': {'turns': len(rows), 'conversations': len({row['dialogue'] for row in rows}),
                          'distinct_question_texts': len({row['question'] for row in rows}),
                          'distinct_gold_chunks': len({c for row in rows for c in row['gold_ids']})},
              'total_token_reduction': 1 - after['total_tokens'] / before['total_tokens'],
              'aggregate_quality_gate_passed': after['correct_and_grounded_turns'] >= before['correct_and_grounded_turns'],
              'quality_changes': {
                  'improved': [c['id'] for c in cases.values() if not c['baseline']['passed'] and c['optimized']['passed']],
                  'regressed': [c['id'] for c in cases.values() if c['baseline']['passed'] and not c['optimized']['passed']],
                  'failed_optimized': [c['id'] for c in cases.values() if not c['optimized']['passed']],
              },
              'limits': [f'{len(rows)} fixed public test turns, one run per arm; no population-wide guarantee.',
                         'This fixture was used during development, not held out from optimization.',
                         'Evidence is frozen, so retrieval/search quality and network import are not benchmarked.',
                         'Quality uses a reference-based model judge, blind to arm labels; it is not a human score.',
                         'Token counts are not monetary costs; provider caching discounts are not modeled.']}
    e70 = read_jsonl(ROOT / 'eval/data/E.jsonl')
    report['e70_membership'] = {'dataset': 'eval/data/E.jsonl', 'sha256': digest(e70),
                                'source_turn_ids': [row['source_turn_id'] for row in e70]}
    report['groups'] = {}
    for name, indices in evaluation_groups(rows, set(report['e70_membership']['source_turn_ids'])).items():
        arms = {arm: summarize_records([all_records[arm][i] for i in indices],
                                       [all_judgments[arm][i] for i in indices])
                for arm in ('baseline', 'optimized')}
        report['groups'][name] = {
            'turn_ids': [rows[i]['id'] for i in indices],
            'conversations': len({rows[i]['dialogue'] for i in indices}),
            'subset_of': 'main_dialogues' if name == 'e70_subset' else None,
            'arms': arms,
            'total_token_reduction': 1 - arms['optimized']['total_tokens'] / arms['baseline']['total_tokens'],
        }
    report['token_reduction_uncertainty'] = conversation_bootstrap(rows, all_records)
    interruptions = {}
    for arm in ('baseline', 'optimized'):
        calls = [call for path in (output / 'interruptions' / arm).glob('*.json')
                 for call in json.loads(path.read_text(encoding='utf-8'))['calls']]
        interruptions[arm] = {'reported_tokens': sum((c['input_tokens'] or 0) + (c['output_tokens'] or 0) for c in calls),
                              'unreported_calls': sum(c['input_tokens'] is None or c['output_tokens'] is None for c in calls),
                              'calls': len(calls)}
    report['interrupted_attempts'] = interruptions
    if any(v['calls'] for v in interruptions.values()):
        report['limits'].append('Provider outages interrupted attempts; their reported tokens and missing usage are listed separately from the completed-turn comparison.')
    dump(output / 'summary.json', report)
    if report_path is not None:
        dump(report_path, {**report, 'cases': list(cases.values())})
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'run', 'judge', 'summarize', 'worker'])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baseline-ref', default='HEAD')
    parser.add_argument('--model', default='deepseek-flash')
    parser.add_argument('--judge-model', help='Independent scoring model; defaults to the task model')
    parser.add_argument('--reuse-baseline', type=Path, help='Reuse a complete run with identical baseline/settings/fixtures')
    parser.add_argument('--arm', choices=['baseline', 'optimized'])
    parser.add_argument('--suite', choices=['pilot', 'full'], default='pilot')
    parser.add_argument('--workers', type=int, default=3, help='Concurrent independent dialogues per arm')
    parser.add_argument('--report', type=Path, help='Export summary, answers, per-call usage and judgments as one JSON file')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    output = args.output_dir.resolve()
    if args.phase == 'prepare':
        prepare(output, args.baseline_ref, args.model, args.reuse_baseline, args.suite)
    elif args.phase == 'worker':
        if not args.arm:
            parser.error('worker requires --arm')
        worker(output, args.arm, args.workers)
    elif args.phase == 'run':
        from local_env import load_local_env
        load_local_env()  # Inherit configured keys via environment, never CLI arguments or reports.
        def launch(arm):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), 'worker', '--arm', arm,
                            '--output-dir', str(output), '--workers', str(args.workers)], cwd=ROOT, env=os.environ.copy(), check=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(launch, [args.arm] if args.arm else ['baseline', 'optimized']))
    elif args.phase == 'judge':
        judge(output, args.judge_model, args.arm, args.workers)
    else:
        summarize(output, args.report)


if __name__ == '__main__':
    main()
