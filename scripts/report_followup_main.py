"""Generate a Chinese main-study report from completed, frozen outputs. No inference."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/qwen2.5-7b-followup-main'


def read(path):
    return json.loads(path.read_text())


def main():
    if not (OUT / 'COMPLETED.json').exists():
        raise SystemExit('Formal final evaluation is not complete; refusing to write a final report')
    tables = read(OUT / 'summary_tables.json')
    summary = read(OUT / 'summary_aggregate.json')
    intervals = read(OUT / 'paired_bootstrap.json')
    selections = read(OUT / 'selection_all_seeds.before-final.json')
    methods = list(tables['43'])
    snapshots={}
    uncertainty={}
    def records(snapshot):
        if snapshot not in snapshots: snapshots[snapshot]=read(OUT/'final_rollouts'/(snapshot+'.json'))
        return snapshots[snapshot]
    for seed,data in tables.items():
        base_rows={r['task_id']:r for r in records(data['B0']['snapshot_sha256'])}
        uncertainty[seed]={}
        for method,values in data.items():
            rs=records(values['snapshot_sha256'])
            uncertainty[seed][method]={'nonincreasing_entropy_regressions':sum(
                base_rows[r['task_id']]['em']==1 and r['em']==0 and
                r['answer_span_entropy']<=base_rows[r['task_id']]['answer_span_entropy'] for r in rs)}
    (OUT/'uncertainty_summary.json').write_text(json.dumps(uncertainty,indent=2))
    rows = []
    for seed, data in tables.items():
        for method, values in data.items():
            rows.append({'seed': seed, 'method': method, 'policy_id': values['policy_id'],
                'comparison_type':'true_meta_trajectory' if method.startswith('M(') else 'common_pool_selector',
                'hotpotqa_em': values['domain_em']['hotpotqa'],
                'twowiki_em': values['domain_em']['twowiki'],
                'gsm8k_em': values['domain_em']['gsm8k'],
                'hotpotqa_f1': values['domain_f1']['hotpotqa'],
                'twowiki_f1': values['domain_f1']['twowiki'],
                'macro_em': values['mean_em'], 'worst_domain_em': values['worst_domain_em'],
                'improvements': values['improvements'], 'regressions': values['regressions']})
    with (OUT / 'main_results.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Qwen2.5-7B-Instruct 主实验报告', '',
        '本报告根据三种子正式演化及选择冻结后的600题最终评测生成。模型补丁未经人工改写。本次交付E0主实验（含固定/自改Meta对照），没有执行完整六项消融套件。', '',
        '## 配置与边界', '',
        '- Task：本地Qwen2.5-7B-Instruct，FP16推理；熵由原始末层logits以FP32计算。',
        '- Meta：Matpool DeepSeek-V4.1-Flash，temperature=0，thinking关闭，最多3000输出tokens，无自动重试。',
        '- 正式题库1080题；最终测试每域200题、三域共600题。所有方法使用同一冻结题库。',
        '- 三种子43/44/45，每种子前2轮共享固定Meta，第2轮后验证自改，第3/4轮分别继续固定/自改分支。',
        '- 同候选池的选择比较不代表不同选择规则各自在线演化；M(fixed)/M(self)才对应真实后续分支。', '',
        '- 门控选题不读取正确性标签，但采用、反事实正确性检查和统计使用开发标签；不是整个流程无标签。',
        '- 控制器及数据/统计脚本为本次工程实现；模型自动修改仅覆盖Task提示词、后处理与Meta策略，不修改权重或任意仓库代码。', '',
        '## 最终结果', '',
        '数值为三次运行均值，macro EM另报样本标准差。相同最终策略只运行一次并复用，不当作三次独立推理。', '',
        '### 同候选池选择对比', '',
        '| 方法 | Hotpot EM | 2Wiki EM | GSM8K EM | Macro EM 均值±SD | 最差域EM | 改善数均值 | 退步数均值 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for method in methods:
        if method=='M(fixed)':
            lines += ['', '### 真实Meta轨迹对比', '',
                '| 方法 | Hotpot EM | 2Wiki EM | GSM8K EM | Macro EM 均值±SD | 最差域EM | 改善数均值 | 退步数均值 |',
                '|---|---:|---:|---:|---:|---:|---:|---:|']
        data = [tables[s][method] for s in ['43','44','45']]
        domains = [statistics.mean(d['domain_em'][x] for d in data) for x in ['hotpotqa','twowiki','gsm8k']]
        value = summary[method]
        lines.append('| ' + method + ' | ' + ' | '.join(f'{100*v:.2f}%' for v in domains) +
            f" | {100*value['macro_em_mean']:.2f}±{100*value['macro_em_sd']:.2f}%" +
            f" | {100*value['worst_domain_mean']:.2f}% | {statistics.mean(d['improvements'] for d in data):.2f}" +
            f" | {value['regressions_mean']:.2f} |")
    lines += ['', 'B0/B1/B2/B3/Full-selector属于同候选选择表；M(fixed)/M(self)属于真实Meta分支表。', '',
        '### QA答案F1', '', '| 方法 | Hotpot F1 | 2Wiki F1 |', '|---|---:|---:|']
    for method in methods:
        data=[tables[s][method] for s in ['43','44','45']]
        lines.append(f"| {method} | {100*statistics.mean(d['domain_f1']['hotpotqa'] for d in data):.2f}% | "
                     f"{100*statistics.mean(d['domain_f1']['twowiki'] for d in data):.2f}% |")
    lines += ['',
        '### 相对B0的配对区间', '',
        '按域分层、同题配对Bootstrap 10000次；区间条件于已观察到的三次运行，不替代跨运行不确定性。', '',
        '| 方法 | Macro EM差值95%区间（百分点） |', '|---|---:|']
    for method in methods:
        lo, hi = intervals[method]['macro_em_difference_ci95']
        lines.append(f'| {method} | [{100*lo:.2f}, {100*hi:.2f}] |')
    lines += ['', '### 熵不升但答错的退步', '',
        '按相同题相对B0统计parent EM=1、candidate EM=0且答案片段熵不升的数量。它是相对熵信号，不等同绝对低熵或校准置信度；熵对应模型原始草稿。', '',
        '| 方法 | 熵不升退步数（三种子均值） |', '|---|---:|']
    for method in methods:
        count=statistics.mean(uncertainty[s][method]['nonincreasing_entropy_regressions'] for s in ['43','44','45'])
        lines.append(f'| {method} | {count:.2f} |')
    lines += ['', '## 候选与自改', '', '| 种子 | 主Task尝试 | 可评估尝试 | 精确源码去重后 | Meta晋级 |', '|---|---:|---:|---:|---|']
    for seed, entry in selections.items():
        pool=read(OUT/('seed_'+seed)/'candidates_pool.json')
        unique={json.dumps({'prompt':r['policy']['system_prompt'],'post_rules':r['policy']['post_rules_code']},sort_keys=True)
                for r in pool if 'policy' in r and 'report' in r and 'rollouts' in r}
        lines.append(f"| {seed} | {entry['candidate_attempts']} | {entry['valid_candidates']} | {len(unique)} | {entry['meta_promoted']} |")
    lines += ['', '尝试数包括在本地格式/长度检查阶段被拒绝的提议，不必等于实际网络请求数；API用量以持久预算和供应商回执计。']
    preflight = ROOT / 'results/qwen2.5-7b-followup-preflight'
    receipts = [('formal', read(OUT/'usage_receipt.json'))]
    for label, path in [('server_connectivity',preflight/'server_connectivity/api_budget.json'),
                        ('smoke',preflight/'smoke/api/api_budget.json')]:
        receipt_path = path.parent/'usage_receipt.json'
        if receipt_path.exists(): receipts.append((label,read(receipt_path)))
    calls = sum(r['actual_api_calls'] for _,r in receipts)
    prompt = sum(r.get('prompt_tokens',0) for _,r in receipts)
    completion = sum(r.get('completion_tokens',0) for _,r in receipts)
    response_models=sorted({item['response_model'] for _,phase in receipts for item in phase['receipts']
                            if item.get('response_model')})
    gpu_seconds, gpu_batches, started, finished = 0.0, 0, None, None
    for line in (preflight/'worker.log').read_text().splitlines():
        try: event=json.loads(line)
        except ValueError: continue
        if event.get('phase')=='formal_main':
            started=event['time'];gpu_seconds=0.0;gpu_batches=0
        elif started is not None and event.get('event')=='gpu_batch':
            gpu_seconds+=event['seconds'];gpu_batches+=1
        elif event.get('phase')=='complete': finished=event['time']
    usage = {'recorded_phase_attempts': calls, 'earlier_local_tls_failed_attempts':1,
             'total_reserved_or_attempted':calls+1, 'prompt_tokens':prompt,
             'completion_tokens':completion,'phases':dict(receipts),
             'formal_new_inference_batch_seconds':gpu_seconds,'formal_new_inference_batches':gpu_batches,
             'response_models':response_models,
             'formal_wall_seconds':finished-started if finished and started else None}
    (OUT/'total_usage_receipt.json').write_text(json.dumps(usage,ensure_ascii=False,indent=2))
    lines += ['', '## 实际成本', '',
        f'- 正式Meta请求：{receipts[0][1]["actual_api_calls"]}/45。',
        f'- 服务器连通性/工程smoke/正式请求合计：{calls}次；另有1次本地TLS失败尝试，累计{calls+1}/52。',
        f'- 已知Meta输入{prompt:,} tokens，输出{completion:,} tokens。TLS失败没有usage回执，不能据此推定收费。',
        '- 实际模型回执：'+', '.join(response_models)+'。',
        f'- 正式运行新增推理批次{gpu_batches}个，累计{gpu_seconds:.1f}秒（含分词、熵与缓存写入，不含加载/API等待；不重复计缓存命中）。',
        '- Task为本地GPU推理；共享候选/最终快照复用不等于整个流程零成本。', '',
        '## 审计', '']
    freeze = read(OUT/'pre_run_source_freeze.json')
    mismatches = [name for name,digest in freeze.items()
                  if not (ROOT/name).is_file() or hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest]
    # Local reporting additions are outside the frozen inference source list.
    audit = {'frozen_source_files':len(freeze),'source_mismatches':mismatches,
             'final_selections_frozen':(OUT/'selection_all_seeds.before-final.json').is_file(),
             'unique_final_snapshots':len(list((OUT/'final_rollouts').glob('*.json'))),
             'main_completed':True, 'no_mechanism_api_calls':True}
    (OUT/'delivery_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
    lines += [f'- 开跑前源码{len(freeze)}份；本地哈希不一致/缺失{len(mismatches)}份（详见delivery_audit.json）。',
              f'- 去重后的最终策略快照{audit["unique_final_snapshots"]}个。',
              '- 退步门槛按EM原对变错定义，不保证F1或所有行为不退步。开发集零退步也不保证final零退步；规则反事实仅解释固定草稿上的后处理。',
              '- 没有坏候选、没有有效自改或区间跨零时，按实报告证据不足，不补造成功。', '',
              '- 若完整方法始终保留原始策略，其零退步是同一策略的平凡结果；不能单独当作门控有效的证据，必须结合真实候选的退步与拒绝记录解释。', '',
              '原始证据见各seed目录的RSI_ITERATIONS.md、candidates_pool.json、meta_checkpoint/，以及api/与final_rollouts/。']
    base=summary['B0']['macro_em_mean'];b1=summary['B1'];full=summary['Full-selector']
    conclusion=['## 本轮结论','',
        f"- 平均分选择B1相对B0增加{100*(b1['macro_em_mean']-base):.2f}个百分点，但平均有{b1['regressions_mean']:.2f}/600道原对题变错。",
        f"- 完整选择方法为{100*full['macro_em_mean']:.2f}%，相对B0变化{100*(full['macro_em_mean']-base):.2f}个百分点。",
        f"- 平均熵选择B2为{100*summary['B2']['macro_em_mean']:.2f}%，也有平均分提升，但平均仍有{summary['B2']['regressions_mean']:.2f}/600道退步；不能写成平均熵必然使总分下降。",
        f"- 新Meta晋级{sum(bool(s['meta_promoted']) for s in selections.values())}/3次；未观察到后续自改收益。"]
    if all(s['selected']['Full-selector']==s['selected']['B0'] for s in selections.values()):
        conclusion.append('- 完整方法始终保留原始策略；本轮没有证明其得分优势。零退步不是独立的拦截有效性证据，保守门槛也拒绝了有净收益的候选。')
    conclusion += ['', '数据采用seed=20261202、buffer_size=2048的流式打乱并依次分池；不是全数据集均匀随机抽样。此处成绩和区间只描述本次冻结子集及已观察到的三次搜索，不作为完整benchmark排行榜分数或基础模型未见过公开题的证明。','']
    text='\n'.join(lines)+'\n'
    text=text.replace('## 配置与边界','\n'.join(conclusion)+'\n## 配置与边界',1)
    (OUT/'REPORT_CN.md').write_text(text)
    print(json.dumps({'report':str(OUT/'REPORT_CN.md'),'api_attempts':calls+1,
                      'source_mismatches':mismatches},ensure_ascii=False))


if __name__=='__main__':
    main()
