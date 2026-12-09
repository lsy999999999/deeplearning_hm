"""Recoverable, budgeted formal study. Never modifies model-authored policy source."""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import random
import time

from .aggregators import aggregate_candidate, build_paired_deltas, evaluate_gate_ablation
from .data_guard import canonical_hash, validate_pool_contract
from .meta_agent import MatpoolMetaClient, MetaResponseError, strict_object, write_json
from .policy_sandbox import InvalidCandidate, call_meta_policy, run_policy
from .run_qwen_rsi_study import (BASE_PROMPT, adoption_allowed, attempt_candidate,
    inspect_candidate, run_task_round)
from .schemas import RolloutRecord, TaskExample, TaskPolicy
from .scoring import score_prediction

ROOT = Path(__file__).resolve().parents[2]
LIMITS = {'hotpotqa': 256, 'twowiki': 256, 'gsm8k': 512}
SEEDS = (43, 44, 45)


def log(event, **data):
    print(json.dumps({'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'event': event, **data},
                     ensure_ascii=False), flush=True)


class RecoverableClient(MatpoolMetaClient):
    """Replay a recorded response on recovery; never dispatch the same purpose twice."""
    def request(self, messages, purpose):
        folders = list(self.output_dir.glob('call_*_' + purpose))
        if folders:
            if len(folders) != 1:
                raise RuntimeError('Ambiguous saved API purpose')
            folder = folders[0]
            old = json.loads((folder / 'request_sanitized.json').read_text())
            if old['messages'] != self.sanitize(messages) or old['model'] != self.model:
                raise RuntimeError('Recovery request differs from frozen request')
            receipt = json.loads((folder / 'usage_receipt.json').read_text())
            if receipt['status'] != 'valid_json':
                raise MetaResponseError('Previous request failed; it is not retried')
            response = json.loads((folder / 'response_raw.json').read_text())
            return strict_object(response['choices'][0]['message']['content'])
        budget_path = self.output_dir / 'api_budget.json'
        if budget_path.exists():
            budget = json.loads(budget_path.read_text())
            if any(a['purpose'] == purpose for a in budget['attempts']):
                raise MetaResponseError('Reserved interrupted request; no automatic retry')
        # A second global cap accounts for preflight + formal attempts.
        total = 1  # earlier local TLS-failed connectivity attempt, counted conservatively
        for p in (ROOT / 'results/qwen2.5-7b-followup-preflight',
                  ROOT / 'results/qwen2.5-7b-followup-main'):
            total += sum(len(json.loads(b.read_text())['attempts']) for b in p.rglob('api_budget.json'))
        if total >= 52:
            raise RuntimeError('Global 52-attempt cap reached')
        log('meta_request', purpose=purpose, prior_total_attempts=total)
        return super().request(messages, purpose)


class CachedRunner:
    """Persist raw drafts after every GPU batch; pure post-rule changes reuse logits."""
    def __init__(self, model_path, cache, batch_size=4):
        from .local_logits_runner import LocalLogitsTaskRunner
        self.raw_runner = LocalLogitsTaskRunner(model_path)
        self.raw_runner.model_id = 'Qwen2.5-7B-Instruct'
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        self.model_hash = canonical_hash({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(model_path).glob('*.json') if p.stat().st_size < 1000000})

    def key(self, task, prompt, batch_size):
        return canonical_hash({'task': task.task_id, 'question': task.question, 'context': task.context,
                               'prompt': prompt, 'limit': LIMITS[task.domain],
                               'batch_size': batch_size, 'model_config': self.model_hash,
                               'entropy_definition': 'raw_last_layer_logits_v1'})

    def run_batch(self, tasks, system_prompt, policy_id, max_new_tokens=256,
                  keep_token_entropies=False, batch_size=None):
        bs = self.batch_size if batch_size is None else batch_size
        by_id = {}
        for domain in LIMITS:
            domain_tasks = sorted((t for t in tasks if t.domain == domain), key=lambda t: t.task_id)
            for offset in range(0, len(domain_tasks), bs):
                chunk = domain_tasks[offset:offset + bs]
                paths = [self.cache / (self.key(t, system_prompt, bs) + '.json') for t in chunk]
                if not all(p.exists() for p in paths):
                    # Recompute the complete original batch, never shape-shift only cache misses.
                    started = time.perf_counter()
                    recs = self.raw_runner.run_batch(chunk, system_prompt, policy_id,
                        max_new_tokens=LIMITS[domain], keep_token_entropies=False, batch_size=bs)
                    for task, path, rec in zip(chunk, paths, recs):
                        write_json(path, {**rec.to_dict(), 'gold_answer': '', 'em': 0.0, 'f1': 0.0})
                    log('gpu_batch', policy=policy_id, domain=domain, offset=offset,
                        total=len(domain_tasks), batch=len(chunk), seconds=time.perf_counter()-started)
                for task, path in zip(chunk, paths):
                    rec = RolloutRecord(**json.loads(path.read_text()))
                    em, f1, extracted = score_prediction(domain, rec.raw_output, task.gold_answer)
                    by_id[task.task_id] = replace(rec, policy_id=policy_id, gold_answer=task.gold_answer,
                                                 em=em, f1=f1, extracted_answer=extracted)
        return [by_id[t.task_id] for t in tasks]


def evaluate(runner, tasks, policy):
    from .policy_sandbox import apply_post_rules
    raw = runner.run_batch(tasks, policy.system_prompt, policy.policy_id)
    rows = [{'answer': r.raw_output, 'question': t.question, 'context': t.context}
            for r, t in zip(raw, tasks)]
    outputs = apply_post_rules(policy.post_rules_code, rows)['outputs']
    final = []
    for rec, output in zip(raw, outputs):
        em, f1, answer = score_prediction(rec.domain, output, rec.gold_answer)
        final.append(replace(rec, em=em, f1=f1, extracted_answer=answer,
            metadata={**rec.metadata, 'post_rules_output': output,
                      'raw_extracted_answer': rec.extracted_answer,
                      'post_rules_sha256': hashlib.sha256(policy.post_rules_code.encode()).hexdigest()}))
    return raw, final


def learning_cases(code, records, tasks, seed, round_id):
    # First sample per-domain learning exposure; identical fixed/self rules.
    rng = random.Random(seed * 100 + round_id)
    lookup = {t.task_id: t for t in tasks}
    exposed = []
    for domain in LIMITS:
        selected = [r for r in records if r.domain == domain]
        rng.shuffle(selected)
        for r in selected[:20]:
            row = r.to_dict()
            task = lookup[r.task_id]
            # Bounded visible context so the existing 60k message guard remains effective.
            row.update(question=task.question, context=task.context[:2000],
                       raw_output=r.raw_output[:1800])
            row.pop('token_entropies', None)
            exposed.append(row)
    cases = call_meta_policy(code, 'select_learning_cases', exposed, 9)
    return cases


def compact_feedback(entry):
    report = entry.get('report') or {}
    return {'policy_id': entry['policy_id'], 'status': entry['status'],
            'aggregation': report.get('aggregation'),
            'domain_changes': report.get('counterfactual', {}).get('domain_em_changes'),
            'regressions': report.get('counterfactual', {}).get('all_regression_ids', [])}


def shadow_update(client, runner, parent, code, pools, feedback, seed, output):
    result_path = output / 'meta_self_update.json'
    request = [{'role': 'system', 'content': (
        'Return ONLY strict JSON with exactly meta_policy_code (complete Python source string) and '
        'change_reason (string). Improve the executable Meta strategy for HotpotQA, 2Wiki, GSM8K. '
        'Preserve select_learning_cases(train_records,max_cases=12), '
        'build_proposal_messages(parent_policy,selected_cases,feedback_history), '
        'build_repair_messages(parent_policy,candidate_policy,counterfactual_report). '
        'Use only pure string/list/dict operations and re/string/math imports. '
        'No files, network, reflection, classes, lambdas or decorators. '
        'Preserve the Task JSON schema and AUDIT_RULES contract. Keep code concise.' )},
        {'role': 'user', 'content': json.dumps({'current_meta_policy': code, 'feedback': feedback}, ensure_ascii=False)}]
    outcome = {'attempted': True, 'promoted': False}
    prefix = 's' + str(seed) + '_meta'
    try:
        obj = client.request(request, prefix + '_self')
        write_json(output / 'meta_candidate_unmodified.json', obj)
        if set(obj) != {'meta_policy_code', 'change_reason'} or not isinstance(obj['meta_policy_code'], str):
            raise InvalidCandidate('Meta response schema')
        new_code = obj['meta_policy_code']
        (output / 'meta_candidate.py').write_text(new_code)
        run_policy(new_code, kind='meta')
        train, dev = pools['train_meta_probe'], pools['dev_meta_probe']
        _, baseline_train = evaluate(runner, train, parent)
        _, baseline_dev = evaluate(runner, dev, parent)
        branches, shadow_pool = {}, []
        for label, source in [('old', code), ('new', new_code)]:
            cases = learning_cases(source, baseline_train, train, seed, 20)
            messages = call_meta_policy(source, 'build_proposal_messages', parent.to_dict(), cases, feedback)
            policy, entry = attempt_candidate(client, messages, prefix + '_shadow_' + label,
                shadow_pool, output, prefix + '_shadow_' + label, parent, 'meta_' + label)
            effective_train, effective_dev = baseline_train, baseline_dev
            valid = False
            if policy is not None:
                try:
                    raw, proposed = evaluate(runner, dev, policy)
                    report = inspect_candidate(baseline_dev, raw, proposed, dev, policy, 12)
                    entry.update(report=report, rollouts=[r.to_dict() for r in proposed])
                    valid = True
                    if adoption_allowed(report):
                        effective_dev = proposed
                        _, effective_train = evaluate(runner, train, policy)
                except InvalidCandidate as exc:
                    entry['error_type'] = type(exc).__name__
            branches[label] = {'train': effective_train, 'dev': effective_dev, 'valid': valid}
        paired = build_paired_deltas(branches['old']['train'] + branches['old']['dev'],
                                    branches['new']['train'] + branches['new']['dev'])
        cut = len(train)
        gain = sum(d.cand_em-d.parent_em for d in paired[cut:])
        safe = not any(d.outcome_bucket == 'regressed' for d in paired)
        outcome.update(dev_gain=gain, no_new_regressions=safe,
            promoted=all(b['valid'] for b in branches.values()) and gain > 0 and safe,
            branches={k: {'valid': b['valid'], 'dev_em': sum(r.em for r in b['dev'])/len(dev)}
                      for k, b in branches.items()})
        write_json(output / 'shadow_candidates.json', shadow_pool)
    except (InvalidCandidate, MetaResponseError) as exc:
        outcome['error_type'] = type(exc).__name__
    write_json(result_path, outcome)
    effective = new_code if outcome['promoted'] else code
    (output / 'meta_policy_next.py').write_text(effective)
    log('meta_checkpoint', seed=seed, **outcome)
    return effective, outcome


def stats(records, baseline=None):
    result = {'n': len(records), 'mean_em': sum(r.em for r in records)/len(records),
              'domain_em': {d: sum(r.em for r in records if r.domain == d)/sum(r.domain == d for r in records)
                            for d in LIMITS},
              'domain_f1': {d: sum(r.f1 for r in records if r.domain == d)/sum(r.domain == d for r in records)
                            for d in LIMITS},
              'generated_at_limit': sum(r.metadata.get('generated_at_limit', False) for r in records)}
    result['worst_domain_em'] = min(result['domain_em'].values())
    if baseline is not None:
        deltas = build_paired_deltas(baseline, records)
        result.update(improvements=sum(d.outcome_bucket == 'improved' for d in deltas),
                      regressions=sum(d.outcome_bucket == 'regressed' for d in deltas))
    return result


def run_seed(client, runner, pools, seed, out):
    out.mkdir(parents=True, exist_ok=True)
    seed_code = Path(__file__).with_name('seed_meta_policy.py').read_text()
    run_policy(seed_code, kind='meta')
    base = TaskPolicy('seed_task', None, BASE_PROMPT, 'AUDIT_RULES = []\n',
                      'meta_seed', 'frozen common baseline', [], [])
    dev_tasks, train_tasks = pools['dev_task'], pools['train_task']
    _, base_dev = evaluate(runner, dev_tasks, base)
    current, current_dev, candidates, history = base, base_dev, [], []
    for round_id in (1, 2):
        _, train = evaluate(runner, train_tasks, current)
        cases = learning_cases(seed_code, train, train_tasks, seed, round_id)
        current, current_dev, entry = run_task_round(client, runner, current, current_dev,
            dev_tasks, seed_code, cases, history, candidates, out, 12,
            prefix=f's{seed}_shared_r{round_id}', meta_id='meta_seed')
        history.append(compact_feedback(entry))
        log('round_done', seed=seed, branch='shared', round=round_id,
            active=current.policy_id, stats=stats(current_dev, base_dev))
    # shadow_update writes its own candidate pool; keep it in a separate directory.
    meta_dir = out / 'meta_checkpoint'
    meta_dir.mkdir(exist_ok=True)
    active_meta, meta_result = shadow_update(client, runner, current, seed_code, pools, history, seed, meta_dir)
    branches = {}
    for branch, code in [('fixed', seed_code), ('self', active_meta)]:
        policy, dev, feedback = current, current_dev, list(history)
        for round_id in (3, 4):
            _, train = evaluate(runner, train_tasks, policy)
            cases = learning_cases(code, train, train_tasks, seed, round_id)
            policy, dev, entry = run_task_round(client, runner, policy, dev, dev_tasks,
                code, cases, feedback, candidates, out, 12,
                prefix=f's{seed}_{branch}_r{round_id}',
                meta_id=branch + ':' + hashlib.sha256(code.encode()).hexdigest())
            feedback.append(compact_feedback(entry))
            log('round_done', seed=seed, branch=branch, round=round_id,
                active=policy.policy_id, stats=stats(dev, base_dev))
        branches[branch] = policy
    # Recompute each candidate's selection metrics relative to the common seed.
    options = {base.policy_id: {'policy': base, 'records': base_dev,
        'aggregation': aggregate_candidate(base.policy_id, build_paired_deltas(base_dev, base_dev)).to_dict(),
        'safe': False}}
    for entry in candidates:
        if 'policy' not in entry or 'report' not in entry or 'rollouts' not in entry:
            continue
        p = TaskPolicy(**entry['policy'])
        records = [RolloutRecord(**r) for r in entry['rollouts']]
        paired = build_paired_deltas(base_dev, records)
        agg = aggregate_candidate(p.policy_id, paired).to_dict()
        options[p.policy_id] = {'policy': p, 'records': records, 'aggregation': agg,
            'safe': agg['regressions'] == 0 and agg['improvements'] > 0 and
                    not entry['report']['counterfactual']['blocked']}
        write_json(out / ('relative_seed_' + p.policy_id + '.json'), [d.to_dict() for d in paired])
    order = [base.policy_id] + sorted(k for k in options if k != base.policy_id)
    def choose(field, safe=False):
        ids = [k for k in order if not safe or options[k]['safe']]
        return max(ids, key=lambda k: options[k]['aggregation'][field]) if ids else base.policy_id
    selected = {'B0': base.policy_id, 'B1': choose('b1_mean_score'),
                'B2': choose('b2_neg_mean_entropy'), 'B3': choose('b3_neg_cvar_delta_h'),
                'Full-selector': choose('b3_neg_cvar_delta_h', True),
                'M(fixed)': branches['fixed'].policy_id, 'M(self)': branches['self'].policy_id}
    selection = {'seed': seed, 'selected': selected,
                 'meta_promoted': meta_result['promoted'], 'candidate_attempts': len(candidates),
                 'valid_candidates': len(options)-1, 'final_read': False}
    policies = {k: v['policy'].to_dict() for k, v in options.items()}
    for p in branches.values():
        policies[p.policy_id] = p.to_dict()
    write_json(out / 'policies.json', policies)
    write_json(out / 'selection.before-final.json', selection)
    write_json(out / 'candidates_pool.json', candidates)
    return selection, policies


def freeze(path, value):
    if path.exists():
        if canonical_hash(json.loads(path.read_text())) != canonical_hash(value):
            raise RuntimeError('Frozen value changed: ' + str(path))
    else:
        with path.open('x') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)


def final_evaluation(runner, source, manifest_dir, out, selections, policies):
    expected_methods = {'B0', 'B1', 'B2', 'B3', 'Full-selector', 'M(fixed)', 'M(self)'}
    if set(selections) != {str(s) for s in SEEDS}:
        raise ValueError('All three seeded selections must exist before opening final gold')
    for seed, selection in selections.items():
        if set(selection['selected']) != expected_methods:
            raise ValueError('Every method selection must be frozen before final')
        if not all(pid in policies[seed] for pid in selection['selected'].values()):
            raise ValueError('Selected policy is missing')
    frozen = out / 'selection_all_seeds.before-final.json'
    freeze(frozen, selections)
    expected = canonical_hash(selections)
    if canonical_hash(json.loads(frozen.read_text())) != expected:
        raise RuntimeError('Final selection mismatch')
    manifest = json.loads((manifest_dir / 'DATA_MANIFEST.json').read_text())
    gold = json.loads((manifest_dir / 'final_gold_sealed.json').read_text())
    if canonical_hash(gold) != manifest['final_gold_sha256']:
        raise RuntimeError('Sealed final hash mismatch')
    final = [TaskExample(**{**t, 'gold_answer': gold[t['task_id']]}) for t in source['final']]
    write_json(out / 'final_open_receipt.json', {'selection_sha256': expected,
               'final_gold_sha256': canonical_hash(gold), 'opened_unix': time.time()})
    all_records, hashes = {}, {}
    for seed, selection in selections.items():
        for method, pid in selection['selected'].items():
            policy = TaskPolicy(**policies[seed][pid])
            key = canonical_hash({'prompt': policy.system_prompt, 'post_rules': policy.post_rules_code})
            hashes[(seed, method)] = key
            if key not in all_records:
                log('final_policy', seed=seed, method=method, policy=pid, snapshot=key)
                _, records = evaluate(runner, final, policy)
                all_records[key] = records
                write_json(out / 'final_rollouts' / (key + '.json'), [r.to_dict() for r in records])
    tables = {}
    for seed, selection in selections.items():
        base = all_records[hashes[(seed, 'B0')]]
        tables[seed] = {method: {'policy_id': pid, 'snapshot_sha256': hashes[(seed, method)],
                                **stats(all_records[hashes[(seed, method)]], base)}
                        for method, pid in selection['selected'].items()}
    write_json(out / 'summary_tables.json', tables)
    paired_intervals(out, all_records, hashes)
    return tables


def paired_intervals(out, records, hashes):
    """Task-paired, domain-stratified intervals conditional on the three observed runs."""
    import numpy as np
    methods = sorted({method for seed, method in hashes})
    base = records[hashes[('43', 'B0')]]
    reference_ids = [r.task_id for r in base]
    base_values = np.array([r.em for r in base])
    indices = {d: np.array([i for i, r in enumerate(base) if r.domain == d]) for d in LIMITS}
    result = {}
    for method in methods:
        values = []
        for seed in SEEDS:
            rs = records[hashes[(str(seed), method)]]
            assert [r.task_id for r in rs] == reference_ids
            values.append([r.em for r in rs])
        observed_mean = np.asarray(values).mean(axis=0)
        rng = np.random.default_rng(20261202)
        candidate_boot, baseline_boot = [], []
        for domain, ix in indices.items():
            draws = rng.choice(ix, size=(10000, len(ix)), replace=True)
            candidate_boot.append(observed_mean[draws].mean(axis=1))
            baseline_boot.append(base_values[draws].mean(axis=1))
        cb, bb = np.array(candidate_boot), np.array(baseline_boot)
        result[method] = {'macro_em_difference_ci95': np.quantile((cb-bb).mean(axis=0), [.025, .975]).tolist(),
            'worst_domain_em_difference_ci95': np.quantile(cb.min(axis=0)-bb.min(axis=0), [.025, .975]).tolist(),
            'bootstrap_samples': 10000, 'seed': 20261202,
            'scope': 'Paired tasks, stratified by domain, conditional on observed 3 runs; not run-level uncertainty'}
    write_json(out / 'paired_bootstrap.json', result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--manifest-dir', default='configs/study_v2')
    parser.add_argument('--output', default='results/qwen2.5-7b-followup-main')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--phase', choices=['main', 'batch-check', 'smoke'], default='main')
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest_dir = ROOT / args.manifest_dir
    source = json.loads((manifest_dir / 'tasks.json').read_text())
    manifest = json.loads((manifest_dir / 'DATA_MANIFEST.json').read_text())
    pools = {p: [TaskExample(**t) for t in rows] for p, rows in source.items() if p != 'final'}
    if args.phase == 'main':
        batch_record = ROOT / 'results/qwen2.5-7b-followup-preflight/batch_check/selected_batch.json'
        if not batch_record.exists() or json.loads(batch_record.read_text()).get('entropy_definition') != 'raw_last_layer_logits_v1':
            raise RuntimeError('Repeat batch preflight using raw unprocessed last-layer logits before formal requests')
    runner = CachedRunner(args.model, ROOT / 'results/qwen2.5-7b-followup-raw-cache', args.batch_size)
    if args.phase == 'batch-check':
        batch_check(runner, pools, out)
        return
    if args.phase == 'smoke':
        smoke(client=None, runner=runner, pools=pools, out=out)
        return
    ledger = json.loads((manifest_dir / 'EXPOSURE_LEDGER.json').read_text())
    validate_pool_contract(manifest['groups'], ledger['task_ids'], formal=True)
    if canonical_hash(source) != manifest['tasks_sha256']:
        raise RuntimeError('Task payload changed after data freeze')
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for base in ['research/verifiable_rsi_v2', 'scripts']
                     for p in (ROOT / base).rglob('*.py')}
    freeze(out / 'pre_run_source_freeze.json', source_hashes)
    freeze(out / 'run_config.json', {'model': args.model, 'batch_size': args.batch_size,
        'limits': LIMITS, 'seeds': SEEDS, 'max_api_calls': 45,
        'entropy_definition': 'raw_last_layer_logits_v1',
        'generation_config': runner.raw_runner.model.generation_config.to_dict(),
        'meta_model': MatpoolMetaClient.model, 'manifest_sha256': canonical_hash(manifest)})
    client = RecoverableClient(out / 'api', max_api_calls=45, main_study=True)
    selections, policies = {}, {}
    for seed in SEEDS:
        selection, ps = run_seed(client, runner, pools, seed, out / ('seed_' + str(seed)))
        selections[str(seed)], policies[str(seed)] = selection, ps
    tables = final_evaluation(runner, source, manifest_dir, out, selections, policies)
    receipt = client.write_usage_summary()
    write_json(out / 'usage_receipt.json', receipt)
    summarize(out, tables, receipt)
    write_json(out / 'COMPLETED.json', {'finished_unix': time.time(),
        'api_calls': receipt['actual_api_calls'], 'final_tasks': len(source['final'])})
    log('study_complete', api_calls=receipt['actual_api_calls'])


def batch_check(runner, pools, out):
    import torch
    tasks = []
    for domain in LIMITS:
        tasks += [t for p in ['dev_task', 'train_task'] for t in pools[p] if t.domain == domain][:8]
    checks = {}
    baseline = None
    for bs in [1, 4, 8]:
        # Same small warmup before each shape, excluded from reported timing.
        runner.raw_runner.run_batch(tasks[:1], BASE_PROMPT, 'warmup', max_new_tokens=16, batch_size=1)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        records = runner.run_batch(tasks, BASE_PROMPT, 'batch_' + str(bs), batch_size=bs)
        seconds = time.perf_counter() - started
        if baseline is None:
            baseline = records
        agreement = sum(a.extracted_answer == b.extracted_answer for a, b in zip(baseline, records))/len(tasks)
        error = sum(abs(a.answer_span_entropy-b.answer_span_entropy) for a, b in zip(baseline, records))/len(tasks)
        checks[str(bs)] = {'seconds': seconds, 'answer_agreement': agreement,
            'entropy_mae': error, 'peak_memory_bytes': torch.cuda.max_memory_allocated(),
            'tokens': sum(r.num_tokens for r in records), 'passed': agreement == 1.0 and error < .005}
        write_json(out / ('batch_' + str(bs) + '.json'), [r.to_dict() for r in records])
        write_json(out / 'batch_equivalence.json', checks)
        log('batch_checked', batch_size=bs, **checks[str(bs)])
    acceptable = [int(k) for k,v in checks.items() if v['passed']]
    winner = min(acceptable, key=lambda k: checks[str(k)]['seconds'])
    write_json(out / 'selected_batch.json', {'batch_size': winner, 'checks': checks,
               'entropy_definition': 'raw_last_layer_logits_v1',
               'note': '24 historical smoke tasks, 8/domain; actual batch=8 is exercised. Fresh batch keys.'})


def smoke(client, runner, pools, out):
    client = RecoverableClient(out / 'api', max_api_calls=5)
    base = TaskPolicy('seed_task', None, BASE_PROMPT, 'AUDIT_RULES=[]', 'meta_seed', 'frozen smoke', [], [])
    code = Path(__file__).with_name('seed_meta_policy.py').read_text()
    train, dev = pools['train_task'], pools['dev_task']
    _, learning = evaluate(runner, train, base)
    _, baseline = evaluate(runner, dev, base)
    cases = learning_cases(code, learning, train, 43, 1)
    candidates = []
    policy, records, entry = run_task_round(client, runner, base, baseline, dev, code, cases, [],
        candidates, out, 4, prefix='smoke_r1', meta_id='meta_seed')
    md = out / 'meta_checkpoint'
    md.mkdir(exist_ok=True)
    _, meta = shadow_update(client, runner, policy, code, pools, [compact_feedback(entry)], 0, md)
    write_json(out / 'smoke_report.json', {'baseline': stats(baseline), 'effective': stats(records, baseline),
        'meta': meta, 'api': client.write_usage_summary(), 'final_read': False})
    log('smoke_complete')


def summarize(out, tables, receipt):
    import statistics
    methods = list(next(iter(tables.values())))
    lines = ['# Qwen2.5-7B-Instruct formal follow-up study', '',
             'Task: local FP16; entropy: FP32 full vocabulary. Meta: ' + MatpoolMetaClient.model,
             '', 'Three independent seeded proposal streams; final = 200 per domain, 600 total.', '',
             '| Method | Hotpot EM | 2Wiki EM | GSM8K EM | Macro EM (mean±sd) | Worst-domain EM | Regressions |',
             '|---|---:|---:|---:|---:|---:|---:|']
    summary = {}
    for method in methods:
        rows = [tables[str(seed)][method] for seed in SEEDS]
        macro = [r['mean_em'] for r in rows]
        summary[method] = {'macro_em_mean': statistics.mean(macro),
            'macro_em_sd': statistics.stdev(macro),
            'worst_domain_mean': statistics.mean(r['worst_domain_em'] for r in rows),
            'regressions_mean': statistics.mean(r['regressions'] for r in rows)}
        ds = [statistics.mean(r['domain_em'][d] for r in rows) for d in LIMITS]
        lines.append('| ' + method + ' | ' + ' | '.join(f'{100*v:.2f}%' for v in ds) +
            f" | {100*statistics.mean(macro):.2f}±{100*statistics.stdev(macro):.2f}% | " +
            f"{100*summary[method]['worst_domain_mean']:.2f}% | {summary[method]['regressions_mean']:.2f} |")
    lines += ['', '## Scope and limitations', '',
        'The common-pool selector comparison and actual fixed/self trajectories are distinct estimands.',
        'No model-authored patch was rewritten. Invalid attempts and unchanged policies remain recorded.',
        'Prompt changes are not causally attributed by post-rule replay. Shared final snapshots are reused.',
        'No mechanism A3/A4 was run. Statistical paired intervals are reported separately when available.',
        '', '## Actual Meta usage', '', '```json', json.dumps(receipt, indent=2), '```']
    (out / 'REPORT_CN.md').write_text('\n'.join(lines) + '\n')
    write_json(out / 'summary_aggregate.json', summary)


if __name__ == '__main__':
    main()
