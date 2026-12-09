"""Rebuild local benchmark payloads from frozen IDs without resampling or model calls."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(os.environ.get('RSI_REPO_ROOT', Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
from research.verifiable_rsi_v2.data_guard import canonical_hash
from scripts.prepare_followup_data import context_text, question_hash


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',default='configs/study_v2/DATA_MANIFEST.json')
    parser.add_argument('--output',default='configs/study_v2')
    args=parser.parse_args()
    from datasets import load_dataset
    manifest=json.loads((ROOT/args.manifest).read_text())
    ids=manifest['groups']['B0']
    wanted={tid for values in ids.values() for tid in values}
    lookup={}
    for domain,source in manifest['sources'].items():
        for split in sorted({tid.split(':',2)[1] for tid in wanted if tid.startswith(domain+':')}):
            pending={tid for tid in wanted if tid.startswith(domain+':'+split+':')}
            ds=load_dataset(source['dataset'],source['config'],revision=source['revision'],split=split,streaming=True)
            ds=ds.map(lambda row,index:{'source_ordinal':index},with_indices=True)
            ds=ds.shuffle(seed=manifest['seed'],buffer_size=2048)
            for row in ds:
                index=row['source_ordinal']
                source_id=str(row.get('_id') or row.get('id') or index)
                tid=domain+':'+split+':'+source_id
                if tid not in pending: continue
                question=str(row['question']).strip()
                context=context_text(row,domain)
                lookup[tid]={'task_id':tid,'domain':domain,
                    'subtask':'arithmetic' if domain=='gsm8k' else str(row.get('type','unknown')),
                    'question':question,'context':context,'gold_answer':str(row['answer']).strip(),
                    'metadata':{'source_id':source_id,'source_split':split,'source_ordinal':index,
                        'question_sha256':question_hash(question),
                        'context_sha256':hashlib.sha256(context.encode()).hexdigest()}}
                pending.remove(tid)
                if not pending: break
            if pending: raise ValueError('Missing frozen IDs: '+str(len(pending)))
            print('REBUILT',domain,split,flush=True)
    sealed={tid:lookup[tid]['gold_answer'] for tid in ids['final']}
    public={pool:[{**lookup[tid],'split':pool,
                  'gold_answer':'' if pool=='final' else lookup[tid]['gold_answer']} for tid in tids]
            for pool,tids in ids.items()}
    assert canonical_hash(public)==manifest['tasks_sha256'],'Rebuilt tasks hash mismatch'
    assert canonical_hash(sealed)==manifest['final_gold_sha256'],'Rebuilt reference hash mismatch'
    output=ROOT/args.output
    output.mkdir(parents=True,exist_ok=True)
    for name,value in [('tasks.json',public),('final_gold_sealed.json',sealed)]:
        path=output/name
        if path.exists():
            assert canonical_hash(json.loads(path.read_text()))==canonical_hash(value),'Existing local data differs'
        else:
            path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    print('REBUILD_HASHES_MATCH',manifest['tasks_sha256'],manifest['final_gold_sha256'])


if __name__=='__main__':
    main()
