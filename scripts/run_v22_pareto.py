"""Development-only V2.2 replay. No final, cache, credentials or network access."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.verifiable_rsi_v2.aggregators import aggregate_candidate
from research.verifiable_rsi_v2.data_guard import canonical_hash
from research.verifiable_rsi_v2.meta_agent import write_json
from research.verifiable_rsi_v2.schemas import PairedTaskDelta

GRID = (0, 1, 2, 3, 5, 8, 'inf')
METHODS = {
    'B1_MeanScore': 'b1_mean_score',
    'B2_MeanEntropy': 'b2_neg_mean_entropy',
    'B3_CVaR': 'b3_neg_cvar_delta_h',
    'B3_MeanStd': 'b3_neg_mean_std_h',
    'B3_WorstDomain': 'b3_neg_worst_domain_delta_h',
    **{f'Full_RiskComposite_beta{b}': b for b in (.1, .25, .5)},
}


def snapshot(policy):
    return canonical_hash({'prompt': policy['system_prompt'], 'post_rules': policy['post_rules_code']})


def eligible(row, limit, bounded, full=False):
    a = row['aggregation']
    return (a['regressions'] <= (float('inf') if limit == 'inf' else limit)
            and a['improvements'] > a['regressions']
            and (not bounded or a['worst_domain_em'] + 1e-12 >= row['parent_worst_domain_em'] - .025)
            and (not full or not row['causal_veto']))


def choose(rows, method):
    key = METHODS[method]
    def order(row):
        a = row['aggregation']
        score = a[key] if isinstance(key, str) else a['mean_em'] - key * a['cvar_delta_entropy']
        return (-score, a['regressions'], -a['improvements'], row['policy_id'])
    return min(rows, key=order) if rows else None


def freeze(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError('Frozen output differs; use a new output directory: ' + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def replay(source, output, historical=None):
    hashes = {}
    def read(relative):
        # Explicit allowlist is the final-data isolation boundary.
        path = Path(relative)
        if not (str(path) == 'COMPLETED.json' or
                (len(path.parts) == 2 and path.parts[0] in {'seed_43', 'seed_44', 'seed_45'} and
                 (path.name in {'candidates_pool.json', 'policies.json'} or path.name.startswith('relative_seed_')))):
            raise ValueError('Not an allowed development input: ' + str(path))
        raw = (source / path).read_bytes()
        hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    read('COMPLETED.json')
    allowed = {f.name for f in fields(PairedTaskDelta)}
    summaries, selected, policies, counts = [], [], {}, {}
    for seed in (43, 44, 45):
        prefix = f'seed_{seed}/'
        policy_map = read(prefix + 'policies.json')
        pool = read(prefix + 'candidates_pool.json')
        rows, reference_ids = [], None
        for entry in pool:
            if not entry.get('report') or not entry.get('rollouts'):
                continue
            if entry['parent_id'] != 'seed_task':
                raise ValueError('Replay requires actual seed parent; do not silently substitute it')
            pid = entry['policy_id']
            raw = read(prefix + f'relative_seed_{pid}.json')
            ds = [PairedTaskDelta(**{k: v for k, v in d.items() if k in allowed}) for d in raw]
            ids = {d.task_id for d in ds}
            if len(ds) != 120 or len(ids) != 120 or Counter(d.domain for d in ds) != Counter(hotpotqa=40, twowiki=40, gsm8k=40):
                raise ValueError('Expected 120 unique development items with balanced domains')
            if reference_ids is not None and ids != reference_ids:
                raise ValueError('Development IDs differ across candidates')
            reference_ids = ids
            if any('_final_' in tid or ':final:' in tid for tid in ids):
                raise ValueError('Final ID in development input')
            agg = aggregate_candidate(pid, ds).to_dict()
            saved = entry['report']['aggregation']
            for k in ('regressions', 'improvements', 'mean_em', 'mean_f1'):
                if abs(agg[k] - saved[k]) > 1e-10:
                    raise ValueError('Saved report differs from paired log: ' + pid + ':' + k)
            parent_domain = {d: sum(x.parent_em for x in ds if x.domain == d) / 40
                             for d in ('gsm8k', 'hotpotqa', 'twowiki')}
            # The historical blocked bit also folded in the obsolete zero-regression gate.
            cf = entry['report']['counterfactual']
            row = {'seed': seed, 'policy_id': pid, 'aggregation': agg,
                   'parent_domain_em': parent_domain, 'parent_worst_domain_em': min(parent_domain.values()),
                   'causal_veto': any(e['implicated_rules'] for e in cf['evidence'])}
            rows.append(row)
            policies[f'{seed}:{pid}'] = entry['policy']
        summaries.extend(rows)
        counts[str(seed)] = len(rows)
        policies[f'{seed}:seed_task'] = policy_map['seed_task']
        for bounded in (True, False):
            mode = 'worst_domain_tolerance_0.025' if bounded else 'net_gain_only'
            for limit in GRID:
                for method in METHODS:
                    candidates = [r for r in rows if eligible(r, limit, bounded, method.startswith('Full_'))]
                    picked = choose(candidates, method)
                    pid = picked['policy_id'] if picked else 'seed_task'
                    selected.append({'seed': seed, 'gate_mode': mode, 'r_max': limit, 'method': method,
                                     'policy_id': pid, 'snapshot_sha256': snapshot(policies[f'{seed}:{pid}']),
                                     'eligible_candidates': len(candidates)})
    output.mkdir(parents=True, exist_ok=True)
    protocol = {'spec_commit': 'f1f2a65', 'r_max': list(GRID), 'methods': list(METHODS),
                'source_hashes': hashes, 'evaluated_per_seed': counts,
                'historical_final_already_opened': True, 'stage': 'development_selection_only',
                'tie_break': 'score desc, regressions asc, improvements desc, policy_id asc',
                'new_api_calls': 0, 'new_gpu_calls': 0}
    working = {'r_max': 2, 'beta': .25, 'domain_drop_tolerance': .025,
               'reason': 'Specification recommendation frozen independently of final; not claimed optimal'}
    for name, value in [('protocol.json', protocol), ('selection_by_rmax.before-final.json', selected),
                        ('dev_candidates_summary.json', summaries), ('working_point.before-final.json', working),
                        ('policies.json', policies)]:
        freeze(output / name, value)
    audit = {'selection_points': len(selected), 'evaluated_per_seed': counts,
             'unique_selected_snapshots': len({x['snapshot_sha256'] for x in selected}),
             'new_api_calls': 0, 'new_gpu_calls': 0, 'final_data_read': False,
             'selection_sha256': hashlib.sha256((output/'selection_by_rmax.before-final.json').read_bytes()).hexdigest()}
    if historical:
        old = json.loads(historical.read_text())
        audit['historical_points'] = len(old)
        audit['historical_selection_exact_match'] = selected == old
        def index(xs):
            return {(r['seed'], r['gate_mode'], str(r['r_max']), r['method']): r for r in xs}
        previous = index(old)
        audit['historical_differences'] = [r for k,r in index(selected).items() if previous.get(k) != r]
    freeze(output/'selection_frozen_receipt.json', {'selection_sha256': audit['selection_sha256'],
           'protocol_sha256': hashlib.sha256((output/'protocol.json').read_bytes()).hexdigest()})
    write_json(output/'development_audit.json', audit)
    text = ['# V2.2 P0 开发扫描实际结果', '',
            f"有效候选合计{sum(counts.values())}，种子分布{counts}；选择点{len(selected)}，去重快照{audit['unique_selected_snapshots']}。",
            '本次只重算已保存的开发日志，未读取最终分数、最终金答案或原始推理缓存；新增API和GPU调用均为0。',
            '历史最终题已经拆封；本分析不能当作新盲测。r_max=2是规格推荐工作点，不是最终集优化结论。',
            f"与历史冻结选择完全一致：{audit.get('historical_selection_exact_match', '未比较')}。",
            '阶段状态：开发扫描完成；最终成绩映射、缺失候选补评测、图表及正式报告尚未完成。']
    (output/'DEVELOPMENT_STATUS.md').write_text('\n\n'.join(text)+'\n')
    return audit


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--source', type=Path, default=ROOT/'results/qwen2.5-7b-followup-main')
    p.add_argument('--output', type=Path, default=ROOT/'results/qwen2.5-7b-v2.2-pareto-20261212')
    p.add_argument('--historical-selection', type=Path, default=ROOT/'results/qwen2.5-7b-v2.2-pareto-private/selection_by_rmax.before-final.json')
    a = p.parse_args()
    print(json.dumps(replay(a.source, a.output, a.historical_selection), ensure_ascii=False))


if __name__ == '__main__':
    main()
