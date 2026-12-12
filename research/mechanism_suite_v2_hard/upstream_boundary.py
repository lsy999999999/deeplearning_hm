"""Isolate the published normalizer's pure boundary; model edits are function patches."""
from __future__ import annotations
import ast
import json
import os
import subprocess
import sys

from research.verifiable_rsi_v2.policy_sandbox import InvalidCandidate,BANNED_NAMES

PROFILE={'_first_name_in_conjunction','_deterministic_rescues','_expand_person_from_heading','_expand_comparison_person'}


def apply_patch(original,replacements):
    if not isinstance(replacements,dict) or not replacements or not set(replacements)<=PROFILE:
        raise InvalidCandidate('Only the declared pure boundary functions may be patched')
    tree=ast.parse(original)
    nodes={node.name:node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in PROFILE}
    edits=[]
    for name,source in replacements.items():
        if not isinstance(source,str):raise InvalidCandidate('Replacement must be model-authored source')
        try:parsed=ast.parse(source)
        except SyntaxError:raise InvalidCandidate('Replacement syntax') from None
        if len(parsed.body)!=1 or not isinstance(parsed.body[0],ast.FunctionDef) or parsed.body[0].name!=name:
            raise InvalidCandidate('One exact named function per patch')
        for node in ast.walk(parsed):
            if isinstance(node,(ast.ClassDef,ast.AsyncFunctionDef,ast.Await,ast.With,ast.Global,ast.Nonlocal,ast.Delete,ast.Yield,ast.YieldFrom)):
                raise InvalidCandidate('Unsupported replacement syntax')
            if isinstance(node,ast.Name) and (node.id in BANNED_NAMES or node.id.startswith('__')):
                raise InvalidCandidate('Forbidden replacement name')
            if isinstance(node,ast.Attribute) and node.attr.startswith('__'):raise InvalidCandidate('Forbidden reflection')
            if isinstance(node,ast.Import) and any(a.name not in {'re','string','math'} for a in node.names):raise InvalidCandidate('Forbidden import')
            if isinstance(node,ast.ImportFrom) and (node.level or node.module not in {'re','string','math'}):raise InvalidCandidate('Forbidden import')
            if isinstance(node,ast.FunctionDef):
                if node.decorator_list:raise InvalidCandidate('Replacement decorator')
                for default in node.args.defaults+[v for v in node.args.kw_defaults if v is not None]:
                    try:ast.literal_eval(default)
                    except (TypeError,ValueError):raise InvalidCandidate('Nonliteral default') from None
        old=nodes[name]
        edits.append((old.lineno-1,old.end_lineno,source.rstrip()+'\n'))
    lines=original.splitlines(True)
    for start,end,text in sorted(edits,reverse=True):lines[start:end]=[text]
    result=''.join(lines)
    ast.parse(result)
    return result


WORKER=r'''
import ast,builtins,json,resource,sys
resource.setrlimit(resource.RLIMIT_CPU,(10,10))
resource.setrlimit(resource.RLIMIT_AS,(512*1024*1024,512*1024*1024))
resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
resource.setrlimit(resource.RLIMIT_NOFILE,(32,32))
data=json.load(sys.stdin)
allowed={'re','string','math','__future__'}
def safe_import(name,globals=None,locals=None,fromlist=(),level=0):
    if level or name not in allowed:raise ValueError('Import denied')
    return builtins.__import__(name,globals,locals,fromlist,0)
names=['str','int','float','bool','list','dict','tuple','set','len','min','max','sum','abs','sorted','enumerate','range','zip','round','any','all','isinstance','reversed','Exception','ValueError','TypeError']
safe={name:getattr(builtins,name) for name in names};safe['__import__']=safe_import
scope={'__builtins__':safe}
exec(compile(data['source'],'<published-boundary>','exec'),scope,scope)
for name in data['disabled']:
    if name not in data['profile']:raise ValueError('Unknown function')
    scope[name]=lambda *args,**kwargs:None
outputs=[];traces=[]
for row in data['rows']:
    trace=[]
    def observe(frame,event,arg):
        name=frame.f_code.co_name
        if name in data['profile']:
            if event=='call':trace.append({'function':name,'event':event,'input':frame.f_locals.get('text')})
            if event=='return':trace.append({'function':name,'event':event,'output':arg})
    if data['trace']:sys.setprofile(observe)
    try:result=scope['_deterministic_rescues'](row['context'],row['question'],row['draft'])
    finally:sys.setprofile(None)
    output=result or row['draft']
    if not isinstance(output,str) or len(output)>100000:raise ValueError('Invalid boundary output')
    outputs.append(output);traces.append(trace)
print(json.dumps({'outputs':outputs,'traces':traces}))
'''


def run(original,rows,disabled=(),trace=False,replacements=None):
    source=apply_patch(original,replacements) if replacements else original
    request={'source':source,'rows':rows,'disabled':list(disabled),'trace':trace,'profile':sorted(PROFILE)}
    try:
        proc=subprocess.run([sys.executable,'-I','-c',WORKER],input=json.dumps(request),text=True,capture_output=True,
                            timeout=12,env={'PATH':os.defpath,'LANG':'C.UTF-8'})
        result=json.loads(proc.stdout)
        if proc.returncode:raise InvalidCandidate('Published boundary failed')
        return result
    except (ValueError,subprocess.TimeoutExpired):raise InvalidCandidate('Published boundary failed or timed out') from None
