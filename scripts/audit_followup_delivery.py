"""Independent delivery audit; refuses to inspect final references before completion."""
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.verifiable_rsi_v2.data_guard import canonical_hash
from research.verifiable_rsi_v2.scoring import score_prediction


def read(path):
    return json.loads(path.read_text())


def main():
    out = ROOT/'results/qwen2.5-7b-followup-main'
    if not (out/'COMPLETED.json').exists():
        raise SystemExit('Final evaluation is not complete; no final references opened')
    manifest_dir = ROOT/'configs/study_v2'
    manifest = read(manifest_dir/'DATA_MANIFEST.json')
    tasks = read(manifest_dir/'tasks.json')
    assert canonical_hash(tasks)==manifest['tasks_sha256']
    gold = read(manifest_dir/'final_gold_sealed.json')
    assert canonical_hash(gold)==manifest['final_gold_sha256']
    selected = read(out/'selection_all_seeds.before-final.json')
    final_open = read(out/'final_open_receipt.json')
    assert canonical_hash(selected)==final_open['selection_sha256']
    expected_ids = {t['task_id'] for t in tasks['final']}
    assert len(expected_ids)==600 and set(gold)==expected_ids
    errors = []
    snapshot_reports = []
    for path in sorted((out/'final_rollouts').glob('*.json')):
        rs = read(path)
        ids = [r['task_id'] for r in rs]
        assert len(ids)==len(set(ids))==600 and set(ids)==expected_ids
        assert all(sum(r['domain']==d for r in rs)==200 for d in ['hotpotqa','twowiki','gsm8k'])
        for r in rs:
            original_gold = gold[r['task_id']]
            assert r['gold_answer']==original_gold
            output = r['metadata']['post_rules_output']
            em, f1, _ = score_prediction(r['domain'],output,original_gold)
            if em!=r['em'] or abs(f1-r['f1'])>1e-10:
                errors.append({'snapshot':path.stem,'task_id':r['task_id'],'error':'score_mismatch'})
            assert r['metadata']['entropy_definition']=='raw_last_layer_logits_v1'
            assert all(math.isfinite(r[k]) and r[k]>=0 for k in ['answer_span_entropy','mean_entropy','max_entropy'])
        snapshot_reports.append({'snapshot':path.stem,'n':len(rs),
            'correct':sum(r['em'] for r in rs),'empty_outputs':sum(not r['raw_output'] for r in rs)})
    for seed, selection in selected.items():
        policies = read(out/('seed_'+seed)/'policies.json')
        for method,pid in selection['selected'].items():
            policy = policies[pid]
            sha = canonical_hash({'prompt':policy['system_prompt'],'post_rules':policy['post_rules_code']})
            assert (out/'final_rollouts'/(sha+'.json')).exists(),(seed,method)
    unchanged_candidates=0
    poolpaths=list(out.glob('seed_*/candidates_pool.json'))+list(out.glob('seed_*/meta_checkpoint/shadow_candidates.json'))
    for poolpath in poolpaths:
        for entry in read(poolpath):
            if 'policy' not in entry: continue
            original=entry['model_json_unmodified']
            policy=entry['policy']
            for field in ['system_prompt','post_rules_code','expected_improvements','expected_invariants']:
                assert policy[field]==original[field],(entry['policy_id'],field)
            assert policy['change_reason']==original['change_reason']
            unchanged_candidates+=1
    unchanged_meta=0
    for path in out.glob('seed_*/meta_checkpoint/meta_candidate_unmodified.json'):
        obj=read(path)
        sourcepath=path.with_name('meta_candidate.py')
        if sourcepath.exists():
            assert sourcepath.read_bytes()==obj['meta_policy_code'].encode()
            unchanged_meta+=1
    model = read(ROOT/'results/qwen2.5-7b-followup-preflight/model_verification.json')
    assert model['all_weights_match']
    source = read(out/'pre_run_source_freeze.json')
    bad = [str(p) for p,h in source.items()
           if not (ROOT/p).exists() or hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    budget = read(out/'api/api_budget.json')
    protected_path=ROOT/'docs/demo_archive/originals-1ad8a37.json'
    protected=read(protected_path)['files'] if protected_path.exists() else {}
    protected_bad=[name for name,h in protected.items() if not (ROOT/name).exists()
                   or hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=h]
    assert len(budget['attempts'])<=45
    receipt = read(out/'usage_receipt.json')
    assert receipt['actual_api_calls']==len(budget['attempts'])
    # Exact secret check without ever writing its value or a matching line.
    env = ROOT/'.env'
    key = next((line.split('=',1)[1].strip() for line in env.read_text().splitlines()
                if line.startswith('MATPOOL_API_KEY=')), '') if env.exists() else ''
    secret_files=[]
    if key:
        for path in out.rglob('*'):
            if path.is_file() and path.suffix in {'.json','.md','.log','.csv','.py'}:
                if key.encode() in path.read_bytes(): secret_files.append(str(path.relative_to(ROOT)))
    result={'passed':not errors and not bad and not secret_files and not protected_bad,
            'score_errors':errors,'source_mismatches':bad,'secret_files':secret_files,
            'historical_protected_files':len(protected),'historical_mismatches':protected_bad,
            'final_tasks':600,'snapshots':snapshot_reports,'formal_api_attempts':len(budget['attempts']),
            'weight_revision':model['hub_revision'],'source_files':len(source)}
    result.update(model_authored_task_sources_checked=unchanged_candidates,
                  model_authored_meta_sources_checked=unchanged_meta)
    (out/'independent_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False))
    raise SystemExit(0 if result['passed'] else 1)


if __name__=='__main__':
    main()
