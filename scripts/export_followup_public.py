"""Export aggregate evidence/code only; keep frozen inputs and raw requests local."""
from __future__ import annotations
import hashlib
import ast
import json
from pathlib import Path
import re
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
PRIVATE=ROOT/'results/qwen2.5-7b-followup-main'
PREFLIGHT=ROOT/'results/qwen2.5-7b-followup-preflight'
PUBLIC=ROOT/'results/qwen2.5-7b-followup-main-public'


def read(path): return json.loads(path.read_text())
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    if not (PRIVATE/'COMPLETED.json').exists() or not read(PRIVATE/'independent_audit.json')['passed']:
        raise SystemExit('Completed study and passing independent audit required')
    restore=read(PREFLIGHT/'service_restore.json')
    if restore['restored_state']!='active' or restore['time']<read(PRIVATE/'COMPLETED.json')['finished_unix']:
        raise SystemExit('Final service restoration evidence required')
    PUBLIC.mkdir(parents=True,exist_ok=True)
    for name in ['main_results.csv','summary_tables.json','summary_aggregate.json','paired_bootstrap.json',
        'usage_receipt.json','total_usage_receipt.json','COMPLETED.json','delivery_audit.json',
        'independent_audit.json','run_config.json','pre_run_source_freeze.json',
        'selection_all_seeds.before-final.json','final_open_receipt.json','uncertainty_summary.json']:
        shutil.copy2(PRIVATE/name,PUBLIC/name)
    report=(PRIVATE/'REPORT_CN.md').read_text()
    report=report.replace('原始证据见各seed目录的RSI_ITERATIONS.md、candidates_pool.json、meta_checkpoint/，以及api/与final_rollouts/。',
        '本公开目录包含聚合统计、策略摘要、源码哈希和用量回执；原始请求、完整逐题输出、冻结题面和金答案按项目AGENTS要求仅保留本地。')
    (PUBLIC/'REPORT_CN.md').write_text(report)
    pre=PUBLIC/'preflight';pre.mkdir(exist_ok=True)
    for name in ['model_verification.json','environment.json','requirements-resolved.txt',
                 'service_restore.json','independent_exposure_scan.json','materialization_check.log']:
        shutil.copy2(PREFLIGHT/name,pre/name)
    for name in ['batch_equivalence.json','selected_batch.json']:
        shutil.copy2(PREFLIGHT/'batch_check'/name,pre/name)
    shutil.copy2(PREFLIGHT/'server_connectivity/usage_receipt.json',pre/'connectivity_receipt.json')
    smoke=read(PREFLIGHT/'smoke/smoke_report.json')
    write(pre/'smoke_summary.json',{k:smoke[k] for k in ['baseline','effective','meta','api','final_read']})
    config=ROOT/'configs/study_v2'
    shutil.copy2(config/'DATA_LICENSES.md',PUBLIC/'DATA_LICENSES.md')
    write(PUBLIC/'data_audit_summary.json',read(config/'manifest_audit.json'))
    write(PUBLIC/'dataset_sources.json',read(config/'DATA_MANIFEST.json')['sources'])
    write(PUBLIC/'data_sampling_protocol.json',{'seed':20261202,'streaming_shuffle_buffer':2048,
        'method':'Shuffle streaming source with fixed buffer, then accept clean rows sequentially into pools; not globally uniform sampling',
        'per_domain_pool_sizes':{'train_task':50,'train_meta_probe':30,'dev_task':40,'dev_meta_probe':40,'final':200}})
    normalized=lambda s:' '.join(s.casefold().split())
    private_questions=[normalized(t['question']) for rows in read(config/'tasks.json').values()
                       for t in rows if t['question'].strip()]
    def safe_to_publish(value):
        def strings(obj):
            if isinstance(obj,dict):
                for v in obj.values(): yield from strings(v)
            elif isinstance(obj,list):
                for v in obj: yield from strings(v)
            elif isinstance(obj,str):
                yield obj
                try:
                    for node in ast.walk(ast.parse(obj)):
                        if isinstance(node,ast.Constant) and isinstance(node.value,str): yield node.value
                except (SyntaxError,ValueError,RecursionError): pass
        text=normalized('\n'.join(strings(value)))
        return not any(q in text for q in private_questions)
    skipped_sources=[]
    for seed_dir in sorted(PRIVATE.glob('seed_*')):
        dest=PUBLIC/seed_dir.name;dest.mkdir(exist_ok=True)
        shutil.copy2(seed_dir/'selection.before-final.json',dest/'selection.before-final.json')
        entries=[]
        for entry in read(seed_dir/'candidates_pool.json'):
            item={k:entry[k] for k in ['policy_id','parent_id','meta_snapshot_id','purpose','status','adopted',
                'error_type','model_json_sha256'] if k in entry}
            if 'policy' in entry:
                policy=entry['policy']
                item['policy_sha256']=hashlib.sha256(json.dumps(policy,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
                if safe_to_publish(policy): item['policy']=policy
                else: skipped_sources.append(entry['policy_id'])
            if 'report' in entry:
                report=entry['report']
                item['aggregation']=report['aggregation']
                item['gate']=report['gate']
                cf=report['counterfactual']
                item['verification']={k:cf[k] for k in ['blocked','domain_em_changes','all_regression_ids','causal_scope']}
            entries.append(item)
        write(dest/'candidates_summary.json',entries)
        meta=seed_dir/'meta_checkpoint'
        shutil.copy2(meta/'meta_self_update.json',dest/'meta_self_update.json')
        for name in ['meta_candidate.py','meta_policy_next.py']:
            path=meta/name
            if path.exists():
                if safe_to_publish(path.read_text()): shutil.copy2(path,dest/name)
                else: skipped_sources.append(seed_dir.name+'/'+name)
    # Publish the exact frozen inference source bytes, without data, environment or history.
    freeze=read(PRIVATE/'pre_run_source_freeze.json')
    archive=PUBLIC/'source_snapshot.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
        for name,digest in freeze.items():
            data=(ROOT/name).read_bytes()
            assert hashlib.sha256(data).hexdigest()==digest
            assert Path(name).suffix=='.py'
            bundle.writestr(name,data)
        for name in ['tests/test_verifiable_rsi_v2.py','tests/test_followup_main.py']:
            bundle.write(ROOT/name,name)
    events=[]
    for line in (PREFLIGHT/'worker.log').read_text().splitlines():
        try: obj=json.loads(line)
        except ValueError: continue
        if obj.get('phase')=='formal_main': events=[]
        events.append(obj)
    (PUBLIC/'execution_events.jsonl').write_text('\n'.join(json.dumps(e,ensure_ascii=False) for e in events)+'\n')
    env=ROOT/'.env'
    key=next((line.split('=',1)[1].strip() for line in env.read_text().splitlines()
              if line.startswith('MATPOOL_API_KEY=')),'') if env.exists() else ''
    for path in PUBLIC.rglob('*'):
        if path.is_file() and path.suffix!='.zip':
            assert not key or key.encode() not in path.read_bytes(),str(path)
    with zipfile.ZipFile(archive) as bundle:
        assert not any(name.endswith('.env') or '/.git/' in name for name in bundle.namelist())
        for name in bundle.namelist():
            assert not key or key.encode() not in bundle.read(name),name
    write(PUBLIC/'publication_audit.json',{'passed':True,'source_files':len(freeze),
        'frozen_inputs_included':False,'raw_model_requests_included':False,'weights_included':False,
        'credentials_included':False,'local_only_policy_sources':skipped_sources})
    (PUBLIC/'README.md').write_text('''# Qwen2.5-7B + DeepSeek 主实验公开结果

[中文主报告](REPORT_CN.md) · [三种子逐组表格](main_results.csv) · [独立审计](independent_audit.json)

本目录发布主实验的汇总、候选摘要、用量回执、实际环境及冻结源码快照。完整题面、金答案、原始Meta请求及逐题输出按项目AGENTS要求留在本地，不包含在Git提交中；它们位于本地 `results/qwen2.5-7b-followup-main/` 与 `configs/study_v2/`。

`source_snapshot.zip` 保存开跑前54份推理源码和2份测试，避免后续仓库改动影响本次代码溯源。`pre_run_source_freeze.json` 是实际源码哈希。报告与导出脚本在实验完成后离线运行，不参与候选生成或选择。

同候选选择对比和真实固定/自改Meta对比是两种不同问题；三次搜索选中相同策略时，600题最终推理复用，不伪称三次独立生成。完整六项消融未在本次执行。

具备本地冻结清单时，可用 `scripts/materialize_followup_manifest.py` 从固定来源revision恢复输入并校验哈希；没有该私有清单时不能据公开汇总声称已独立复现所有逐题结果。
''')
    print(json.dumps({'public_directory':str(PUBLIC),'files':sum(p.is_file() for p in PUBLIC.rglob('*')),
                      'local_only_policy_sources':skipped_sources},ensure_ascii=False))


if __name__=='__main__': main()
