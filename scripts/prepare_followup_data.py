"""Freeze audited three-domain pools before any formal model proposals."""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.verifiable_rsi_v2.data_guard import GROUPS, POOLS, canonical_hash, validate_pool_contract
from research.verifiable_rsi_v2.meta_agent import write_json

SOURCES = {
    'hotpotqa': ('hotpotqa/hotpot_qa', 'distractor', 'validation'),
    'twowiki': ('framolfese/2WikiMultihopQA', 'default', 'validation'),
    'gsm8k': ('openai/gsm8k', 'main', 'test'),
}
COUNTS = dict(zip(POOLS, (50, 30, 40, 40, 200)))


def question_hash(text):
    return hashlib.sha256(' '.join(str(text).casefold().split()).encode()).hexdigest()


def exposure_ledger(root):
    ids, questions, locations = set(), set(), []

    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {'task_id', 'id', '_id'} and isinstance(item, (str, int)):
                    ids.add(str(item))
                if key in {'question', 'problem'} and isinstance(item, str) and len(item) > 8:
                    questions.add(question_hash(item))
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for directory in ('results', 'docs', 'research', 'implementation/results'):
        base = root / directory
        for path in sorted(base.rglob('*')) if base.exists() else []:
            if not path.is_file() or path.suffix not in {'.json', '.jsonl', '.md', '.parquet', '.py'}:
                continue
            before = (len(ids), len(questions))
            if path.suffix == '.parquet':
                import pyarrow.parquet as pq
                for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
                    walk(batch.to_pylist())
            else:
                text = path.read_text(errors='replace')
                if path.suffix in {'.json', '.jsonl'}:
                    try:
                        walk(json.loads(text))
                    except json.JSONDecodeError:
                        for line in text.splitlines():
                            try:
                                walk(json.loads(line))
                            except json.JSONDecodeError:
                                pass
                # Also recover embedded JSON/repr in markdown and prompt fixtures.
                for match in re.finditer(r'''["'](?:task_id|_id|id)["']\s*:\s*["']([^"'\n]+)["']''', text):
                    ids.add(match.group(1))
                for match in re.finditer(r'"(?:question|problem)"\s*:\s*("(?:[^"\\]|\\.)*")', text):
                    try:
                        questions.add(question_hash(json.loads(match.group(1))))
                    except json.JSONDecodeError:
                        pass
                for match in re.finditer(r"'(?:question|problem)'\s*:\s*'([^'\n]{9,})'", text):
                    questions.add(question_hash(match.group(1)))
            if before != (len(ids), len(questions)):
                locations.append(str(path.relative_to(root)))
    return {'task_ids': sorted(ids), 'question_sha256': sorted(questions),
            'evidence_files': locations, 'normalization': 'casefold + whitespace collapse'}


def context_text(row, domain):
    if domain == 'gsm8k':
        return ''
    ctx = row.get('context', '')
    if isinstance(ctx, dict):
        ctx = list(zip(ctx.get('title', []), ctx.get('sentences', [])))
    if isinstance(ctx, list):
        return '\n'.join('[' + str(x[0]) + '] ' +
                         (' '.join(map(str, x[1])) if isinstance(x[1], list) else str(x[1]))
                         for x in ctx if isinstance(x, (tuple, list)) and len(x) == 2)
    return str(ctx)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='configs/study_v2')
    parser.add_argument('--seed', type=int, default=20261202)
    args = parser.parse_args()
    out = ROOT / args.output
    if (out / 'DATA_MANIFEST.json').exists():
        raise SystemExit('Frozen manifest exists; refusing to overwrite')
    from datasets import load_dataset
    from huggingface_hub import HfApi
    ledger = exposure_ledger(ROOT)
    old_ids, old_q = set(ledger['task_ids']), set(ledger['question_sha256'])
    write_json(out / 'EXPOSURE_LEDGER.json', ledger)
    pools = {p: [] for p in POOLS}
    used_ids, used_q, audits, provenance = set(), set(), {}, {}
    for domain, (repo, config, final_split) in SOURCES.items():
        info = HfApi().dataset_info(repo)
        card = info.card_data.to_dict() if info.card_data is not None else {}
        provenance[domain] = {'dataset': repo, 'config': config, 'revision': info.sha,
                              'card_license': card.get('license'),
                              'source_url': 'https://huggingface.co/datasets/' + repo}
        for split in ('train', final_split):
            print('PREPARE', domain, split, info.sha, flush=True)
            ds = load_dataset(repo, config, split=split, revision=info.sha, streaming=True)
            # Carry source ordinal through shuffling to resolve historical GSM8K index aliases.
            ds = ds.map(lambda row, index: {'source_ordinal': index}, with_indices=True)
            ds = ds.shuffle(seed=args.seed, buffer_size=2048)
            destinations = ['final'] if split == final_split else list(POOLS[:-1])
            dest_index = 0
            counts = Counter()
            for row in ds:
                counts['seen'] += 1
                ordinal = row['source_ordinal']
                source_id = str(row.get('_id') or row.get('id') or ordinal)
                tid = domain + ':' + split + ':' + source_id
                aliases = {source_id, tid, domain + ':' + source_id}
                aliases |= ({'hp_' + source_id} if domain == 'hotpotqa' else
                            {'2wiki_' + source_id} if domain == 'twowiki' else
                            {'gsm8k_' + str(ordinal), 'gsm8k:' + str(ordinal)})
                q = str(row.get('question', '')).strip()
                qh = question_hash(q)
                if aliases & old_ids or qh in old_q:
                    counts['historical_excluded'] += 1
                    continue
                if tid in used_ids or qh in used_q:
                    counts['duplicate_excluded'] += 1
                    continue
                context = context_text(row, domain)
                gold = str(row.get('answer', '')).strip()
                if not q or not gold or (domain != 'gsm8k' and not context):
                    counts['invalid_excluded'] += 1
                    continue
                pool = destinations[dest_index]
                pools[pool].append({'task_id': tid, 'domain': domain,
                    'subtask': 'arithmetic' if domain == 'gsm8k' else str(row.get('type', 'unknown')),
                    'question': q, 'context': context, 'gold_answer': gold, 'split': pool,
                    'metadata': {'source_id': source_id, 'source_split': split,
                                 'source_ordinal': ordinal, 'question_sha256': qh,
                                 'context_sha256': hashlib.sha256(context.encode()).hexdigest()}})
                used_ids.add(tid)
                used_q.add(qh)
                counts['accepted'] += 1
                if sum(t['domain'] == domain for t in pools[pool]) == COUNTS[pool]:
                    dest_index += 1
                    if dest_index == len(destinations):
                        break
            if dest_index != len(destinations):
                raise ValueError('Insufficient clean examples: ' + domain + '/' + split)
            audits[domain + '/' + split] = dict(counts)
    ids = {p: [t['task_id'] for t in rows] for p, rows in pools.items()}
    groups = {group: ids for group in GROUPS}
    audit = validate_pool_contract(groups, ledger['task_ids'], formal=True)
    sealed = {t['task_id']: t['gold_answer'] for t in pools['final']}
    public = {p: [{**t, 'gold_answer': ''} if p == 'final' else t for t in rows]
              for p, rows in pools.items()}
    # final IDs/questions are present for subsequent evaluation; Meta never receives this pool.
    write_json(out / 'tasks.json', public)
    write_json(out / 'final_gold_sealed.json', sealed)
    write_json(out / 'manifest_audit.json', {**audit, 'historical_question_overlap': len(used_q & old_q),
                                          'exclusions': audits})
    write_json(out / 'DATA_MANIFEST.json', {'seed': args.seed, 'sources': provenance,
        'groups': groups, **audit, 'exclusions': audits, 'tasks_sha256': canonical_hash(public),
        'final_gold_sha256': canonical_hash(sealed), 'final_question_hashes':
        [t['metadata']['question_sha256'] for t in public['final']]})
    licenses = ['# Formal benchmark provenance and license audit', '',
                'Dataset-card metadata captured at the frozen revision; source license scope must be read with each linked card.', '']
    for domain, meta in provenance.items():
        licenses += [f"- {domain}: [{meta['dataset']}]({meta['source_url']}), revision `{meta['revision']}`, "
                     f"card license `{meta['card_license']}`."]
    (out / 'DATA_LICENSES.md').write_text('\n'.join(licenses) + '\n')
    print('FROZEN', {p: len(v) for p, v in pools.items()}, flush=True)


if __name__ == '__main__':
    main()
