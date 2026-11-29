"""Preserve past evidence and expose actual helper decisions, with zero API."""
import argparse
import json
import subprocess
from pathlib import Path

import run_meta_role_repair as experiment
from run_upstream_diagnosis import digest, dump, load_module


def audit(root):
    result = experiment.audit(root)
    preserved = {}
    for folder in ['upstream-diagnosis-20261129', 'conservative-repair-20261129', 'evidence-selection-20261129',
                   'meta-self-repair-20261129', 'meta-self-repair-20261129-recovery', 'meta-self-repair-20261129-refinement']:
        base = experiment.ROOT / 'results' / folder
        manifest = experiment.read(base / 'MANIFEST.sha256.json')
        for name, sha in manifest.items():
            assert digest((base/name).read_bytes()) == sha, (folder,name)
        preserved[folder] = len(manifest)
    demos = experiment.read(experiment.ROOT/'docs/demo_archive/originals-1ad8a37.json')['files']
    for name, sha in demos.items():
        assert digest((experiment.ROOT/name).read_bytes()) == sha, name
    for name in ['results/RSI_ITERATIONS.md','docs/experiment-records.md']:
        before = subprocess.check_output(['git','show','dff3c1b:'+name],cwd=experiment.ROOT)
        assert (experiment.ROOT/name).read_bytes().startswith(before)
    traces = {}
    unique = {}
    cases = [c for c in experiment.read(root/'cases.sealed.json') if c['split']=='final']
    for label in ['T2','fixed-M1','recursive-M2']:
        snapshot = experiment.Snapshot.load(root/'snapshots'/(label+'.json'))
        rows = []
        with snapshot.check_out() as folder:
            module = load_module(folder/experiment.loop.TASK_PATH)
            events = []
            for name in ['_name_for_role_in_conjunction','_conjunction_shares_role',
                         '_first_name_in_conjunction','_question_expects_multiple_people']:
                if hasattr(module,name):
                    function = getattr(module,name)
                    def wrapper(*args, _name=name, _function=function, **kwargs):
                        value = _function(*args,**kwargs)
                        events.append({'function':_name,'returned':value})
                        return value
                    setattr(module,name,wrapper)
            for c in cases:
                events.clear()
                t = c['task']
                answer = module._deterministic_rescues(t['context'],t['question'],c['draft']) or c['draft']
                rows.append({'id':c['id'],'mechanism':c['mechanism'],'question':t['question'],
                    'context':t['context'],'draft':c['draft'],'expected':t['expected'],
                    'output':answer,'events':list(events)})
        saved = experiment.read(root/'evaluations'/(label+'-final.json'))
        assert [(r['id'],r['output']) for r in rows] == [(r['id'],r['output']) for r in saved]
        traces[label] = rows
        seen = {}
        by_id = {r['id']:r for r in saved}
        for c in cases:
            key = (c['task']['question'],c['task']['context'],c['draft'])
            seen[key] = by_id[c['id']]['exact_match']
        unique[label] = {'n_unique_inputs':len(seen),'correct':sum(seen.values())}
    return {**result,'past_evidence_manifests_verified':preserved,'original_demo_files_verified':len(demos),
        'old_journal_prefixes_preserved':True,'final_unique_input_results':unique,
        'actual_helper_traces':traces,'evidence_auditor_sha256':digest(Path(__file__).read_bytes())}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    checked=audit(args.run)
    dump(args.output,checked)
    print(json.dumps({'status':checked['status'],'evaluations':len(checked['replayed_evaluations']),
        'api_requests':0,'demos':checked['original_demo_files_verified']}))
