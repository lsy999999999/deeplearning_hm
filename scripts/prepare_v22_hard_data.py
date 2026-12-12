"""Download pinned real training rows for hard-suite curation; never synthesize questions."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
from urllib.parse import urlparse

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.prepare_followup_data import context_text,question_hash
from research.verifiable_rsi_v2.data_guard import canonical_hash
from research.verifiable_rsi_v2.meta_agent import write_json


def template_hash(question):
    text=re.sub(r'\b[A-Z][\w-]*(?:\s+[A-Z][\w-]*)*','ENTITY',question)
    text=re.sub(r'\d+(?:[.,]\d+)*','NUM',text)
    return question_hash(text)


def real_training_rows(source,domain,root):
    """Read a pinned source shard directly, avoiding unrelated Hub metadata probes."""
    import requests
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    endpoint=os.environ.get('HF_ENDPOINT','https://huggingface.co').rstrip('/')
    url=endpoint+'/api/datasets/'+source['dataset']+'/revision/'+source['revision']
    response=None
    for attempt in range(3):
        try:
            response=requests.get(url,timeout=45)
            response.raise_for_status()
            break
        except requests.RequestException:
            if attempt==2:raise
            time.sleep(2)
    names=[row['rfilename'] for row in response.json()['siblings']]
    shards=[name for name in names if 'train' in name and name.endswith('.parquet')]
    if domain=='hotpotqa':shards=[name for name in shards if name.startswith('distractor/')]
    if domain=='gsm8k':shards=[name for name in shards if name.startswith('main/')]
    if not shards:raise RuntimeError('Pinned dataset exposes no train parquet: '+source['dataset'])
    for shard in sorted(shards):
        path=Path(hf_hub_download(source['dataset'],shard,repo_type='dataset',revision=source['revision'],
                  local_dir=str(root/'.runtime/v22-public-sources'/domain)))
        file_hash=hashlib.sha256(path.read_bytes()).hexdigest()
        print(json.dumps({'event':'public_source_shard_downloaded','domain':domain,'file':shard,
                          'sha256':file_hash}),flush=True)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            for row in batch.to_pylist():
                yield row,{'source_file':shard,'source_file_sha256':file_hash}


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--old-manifest',type=Path,default=ROOT/'configs/study_v2')
    p.add_argument('--output',type=Path,default=ROOT/'results/qwen2.5-7b-v2.2-hard-mechanism-private/data')
    p.add_argument('--per-domain',type=int,default=800)
    a=p.parse_args()
    # Preserve normal HTTPS hostname/certificate validation while avoiding a
    # fresh, intermittently failing DNS query for every Hub metadata request.
    host=urlparse(os.environ.get('HF_ENDPOINT','https://huggingface.co')).hostname
    original_resolver=socket.getaddrinfo
    answers=None
    for attempt in range(5):
        try:
            answers=original_resolver(host,443,type=socket.SOCK_STREAM)
            break
        except socket.gaierror:
            if attempt==4:raise
            time.sleep(1)
    def cached_resolver(name,port,*args,**kwargs):
        if name==host and str(port)=='443':return answers
        return original_resolver(name,port,*args,**kwargs)
    socket.getaddrinfo=cached_resolver
    manifest=json.loads((a.old_manifest/'DATA_MANIFEST.json').read_text())
    old=json.loads((a.old_manifest/'tasks.json').read_text())
    excluded_ids={r['task_id'] for rows in old.values() for r in rows}
    excluded_questions={question_hash(r['question']) for rows in old.values() for r in rows}
    final_ids={r['task_id'] for r in old['final']}
    final_questions={question_hash(r['question']) for r in old['final']}
    a.output.mkdir(parents=True,exist_ok=True)
    write_json(a.output/'final_exclusions.json',{'task_ids':sorted(final_ids),'question_sha256':sorted(final_questions)})
    all_rows=[];audits={}
    for domain,source in manifest['sources'].items():
        path=a.output/f'{domain}.json'
        if path.exists():
            saved=json.loads(path.read_text())
            if len(saved)!=a.per_domain:raise ValueError('Existing data pool size differs')
            all_rows.extend(saved)
            continue
        config='distractor' if domain=='hotpotqa' else 'main' if domain=='gsm8k' else 'default'
        dataset=real_training_rows(source,domain,ROOT)
        rows=[];counts=Counter();seen=set()
        # Source order, not an unstable reservoir: every ordinal is recorded.
        for ordinal,(row,file_provenance) in enumerate(dataset):
            counts['seen']+=1
            sid=str(row.get('_id') or row.get('id') or ordinal)
            tid=f'{domain}:train:{sid}'
            q=str(row.get('question','')).strip();qh=question_hash(q)
            if tid in excluded_ids or qh in excluded_questions or qh in seen:
                counts['excluded']+=1;continue
            context=context_text(row,domain);gold=str(row.get('answer','')).strip()
            if not q or not gold or (domain!='gsm8k' and not context):counts['invalid']+=1;continue
            original={'dataset':source['dataset'],'revision':source['revision'],'split':'train',
                      'source_id':sid,'source_ordinal':ordinal,'question_sha256':qh,
                      'context_sha256':hashlib.sha256(context.encode()).hexdigest(),**file_provenance}
            rows.append({'task_id':tid,'domain':domain,'subtask':str(row.get('type','arithmetic' if domain=='gsm8k' else 'unknown')),
                'question':q,'context':context,'gold_answer':gold,'split':'mechanism_curation',
                'metadata':{'provenance':original,'article_ids':[s.casefold().strip() for s in re.findall(r'^\[([^\]]+)\]',context,re.M)],
                            'question_template_sha256':template_hash(q)}})
            seen.add(qh)
            if len(rows)==a.per_domain:break
        if len(rows)!=a.per_domain:raise ValueError('Insufficient real rows: '+domain)
        write_json(path,rows);audits[domain]=dict(counts);all_rows.extend(rows)
        print(json.dumps({'event':'hard_real_data_ready','domain':domain,'rows':len(rows),'counts':counts}),flush=True)
    assert not {r['task_id'] for r in all_rows}&final_ids
    assert not {question_hash(r['question']) for r in all_rows}&final_questions
    assert len({r['task_id'] for r in all_rows})==len(all_rows)
    write_json(a.output/'tasks.json',all_rows)
    write_json(a.output/'DATA_READY.json',{'time':time.time(),'rows':len(all_rows),'sources':manifest['sources'],
        'per_domain':a.per_domain,'task_pool_sha256':canonical_hash(all_rows),'zero_historical_final_overlap':True,
        'audits':audits,'scope':'Real public training source pool; no hard mechanism units or model drafts yet'})


if __name__=='__main__':main()
