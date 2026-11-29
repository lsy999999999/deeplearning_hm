"""Frozen equal-Task-budget comparison of fixed M1 and self-modified M2.

Three paid calls maximum: one executable Meta self-edit, one Task patch per
arm. Model edits are applied verbatim. Previous final cases become learning.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import difflib
import getpass
import json
import os
import subprocess
import tempfile
from pathlib import Path

from openai import AsyncOpenAI
from flashrsi.core.snapshot import Snapshot
import run_meta_self_repair as loop
from continue_meta_self_repair import corrected_validator
from run_upstream_diagnosis import BudgetClient, apply_edits, decode, digest, dump

ROOT = loop.ROOT
PRIOR = ROOT / 'results/meta-self-repair-20261129-refinement'
RECOVERY = ROOT / 'results/meta-self-repair-20261129-recovery'
EDITABLE = loop.HELPERS | {'_name_for_role_in_conjunction'}


def read(path):
    return json.loads(path.read_text())


def validate(source, kind, original=None):
    # The prior model introduced this helper; expose it for this NEW run.
    # Do not modify historical validators or frozen driver bytes.
    previous = loop.HELPERS
    try:
        loop.HELPERS = EDITABLE
        corrected_validator(source, kind, original)
    finally:
        loop.HELPERS = previous


def target_excerpt(source):
    lines = source.splitlines(True)
    return '\n\n'.join(''.join(lines[n.lineno-1:n.end_lineno]) for n in ast.parse(source).body
                        if isinstance(n, ast.FunctionDef) and n.name in EDITABLE)


def commit(root, parent, path, reply, label, kind):
    source = loop.source_of(parent, path)
    after = apply_edits(source, reply)
    validate(after, kind, source)
    if kind == 'meta':
        for mode in ['self', 'task']:
            loop.execute_policy(after, mode, 'sample source', [], [])
    with parent.check_out() as folder:
        (folder / path).write_text(after)
        child = parent.commit(folder)
    child.save(root / 'snapshots' / (label + '.json'))
    directory = root / 'versions' / label
    (directory / path).parent.mkdir(parents=True)
    (directory / path).write_text(after)
    (directory / 'change.diff').write_text(''.join(difflib.unified_diff(source.splitlines(True), after.splitlines(True),
        fromfile=parent.id+'/'+path, tofile=child.id+'/'+path)))
    dump(directory / 'change.json', {'subject': kind, 'parent_snapshot': parent.id, 'snapshot': child.id,
        'path': path, 'model_reason': reply['reason'], 'source_sha256': digest(after.encode())})
    return child


def prepare(root):
    for base in [PRIOR, RECOVERY]:
        for name, sha in read(base / 'MANIFEST.sha256.json').items():
            assert digest((base / name).read_bytes()) == sha, name
    root.mkdir(parents=True, exist_ok=False)
    (root / 'snapshots').mkdir()
    Snapshot.load(PRIOR / 'snapshots/M1.json').save(root / 'snapshots/M1.json')
    Snapshot.load(PRIOR / 'snapshots/T2.json').save(root / 'snapshots/T2.json')
    cases = read(PRIOR / 'cases.sealed.json')
    for case in cases:
        case['previous_split'] = case['split']
        case['split'] = 'learning'
    # Two new entities x eight mechanisms x two name orders = 32 final probes.
    # Construct and freeze before any policy or Task model response this run.
    for entity, (film, other, person, second) in enumerate([
        ('Silver Lantern', 'Amber Harbor', 'Ada Quinn', 'Bram Frost'),
        ('Velvet Horizon', 'Ivory Orchard', 'Celia North', 'Dorian West'),
    ]):
        variants = [
            ('target_binding', f'Who directed {film}?', f'{person} directed {other}. {second} directed {film}.', second),
            ('negation', f'Who directed {film}?', f'{film} was not directed by {person}. {second} directed {film}.', second),
            ('joint_role', f'Who directed {film}?', f'{film} was directed by {person} and {second}.', None),
            ('unknown_preserve', f'Who directed {film}?', f'{person} and {second} attended a screening of {film}.', None),
            ('nominal_role', f'Who directed {film}?', f'The director of {film} was {second}; {person} acted in the film.', second),
            ('passive_role', f'Who directed {film}?', f'{film} was directed by {second}. {person} starred in {film}.', second),
            ('plural_cast', f'Who comprise the principal cast of {film}?', f'{film} stars {person} and {second}.', None),
            ('single_preserve', f'Who directed {film}?', f'{second} directed {film}. {person} acted in {film}.', second),
        ]
        for index, (mechanism, question, context, expected) in enumerate(variants):
            for order in range(2):
                draft = f'{person} and {second}' if order == 0 else f'{second} and {person}'
                if mechanism == 'single_preserve':
                    draft = second  # duplicate orders intentionally share singleton input
                tid = f'role-final-{entity}-{index}-{order}'
                cases.append({'id': tid, 'split': 'final', 'mode': 'function_boundary', 'mechanism': mechanism,
                    'draft': draft, 'task': {'task_id': tid, 'question': question, 'context': context,
                    'expected': expected or draft, 'source': 'new_synthetic_role_control; unknown expects preservation'}})
    dump(root / 'cases.sealed.json', cases)
    dump(root / 'freeze.json', {
        'driver_sha256': digest(Path(__file__).read_bytes()),
        'files': {str(p.relative_to(root)): digest(p.read_bytes()) for p in root.rglob('*') if p.is_file()},
        'dependencies': {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in [
            Path(loop.__file__), ROOT/'scripts/continue_meta_self_repair.py', ROOT/'scripts/run_upstream_diagnosis.py',
            ROOT/'FlashRSI/flashrsi/core/snapshot.py', ROOT/'FlashRSI/flashrsi/benchmarks/_official_qa/_hotpot.py']},
        'protocol': {'target_model': 'DeepSeek-V4-Flash', 'max_requests': 3, 'max_reported_tokens': 65000,
                     'max_reserved_bytes_plus_output': 280000, 'retries': 0},
        'design': 'Both arms start at exact same Task T2 and receive same learning evidence and feedback. Fixed arm uses M1; recursive arm self-edits M1 to M2. One Task repair request per arm, no Task feedback refinement. Self-edit is an extra charged request, reported separately. Invalid self-edit stops recursive arm without substitution.',
        'acceptance': 'Task: strict learning EM gain, no per-case EM regressions. Meta: recursive Task must strictly improve on fixed Task learning results with no regressions. Final evaluated after selection is frozen; never sent to model.',
        'scope': '41 previously exposed component boundaries become learning, including previous 14 finals. 32 new synthetic final probes (30 unique inputs: singleton duplicated twice); not full-Agent QA.',
        'editable_functions': sorted(EDITABLE),
        'scope_change': 'Allow editing the role helper actually introduced by prior model; signatures, noneditable functions, imports, globals and auxiliary model requests remain fixed.',
        'visible_evidence': 'All function-boundary learning cases plus focal real two-actor recorded case; all learning outputs supplied as feedback. No final material in API requests.'})


def verify(root):
    frozen = read(root / 'freeze.json')
    assert frozen['driver_sha256'] == digest(Path(__file__).read_bytes()), 'Frozen driver changed'
    for name, sha in frozen['files'].items():
        assert digest((root / name).read_bytes()) == sha, name
    for name, sha in frozen['dependencies'].items():
        assert digest((ROOT / name).read_bytes()) == sha, name
    return frozen


def messages_for(root, label, meta, mode, target, evidence, feedback):
    inputs = {'mode': mode, 'target_source': target, 'evidence': evidence, 'feedback': feedback}
    messages = loop.execute_policy(loop.source_of(meta, loop.META_PATH), mode, target, evidence, feedback)
    if mode == 'self':
        messages.append({'role': 'user', 'content':
            'Edit YOUR runtime/repair_policy.py, the supplied target source. '
            'Return JSON {"reason":"...","source":"complete revised Python source"}. '
            'Keep both public interfaces and modes. Your executable code will build the recursive arm Task request. '
            'Do not edit Task code in this reply. Do not alter model, budget, grader, or input provenance.'})
    else:
        messages.append({'role': 'user', 'content':
            'The target_source supplies the four editable existing helpers, including the role helper from your previous Task patch. '
            'Other helpers such as _appears_in are available and must not be redefined. '
            'Return only exact unique substring edits and your reason. New helpers must use only the existing re import. '
            'Do not use names, titles, case IDs, reference strings or answer lookups as special cases.'})
    dump(root / 'policy-inputs' / (label + '.json'), {'meta_snapshot': meta.id, **inputs})
    dump(root / 'activations' / (label + '.json'), {'meta_snapshot': meta.id,
        'policy_sha256': digest(loop.source_of(meta, loop.META_PATH).encode()), 'messages_sha256': digest(messages)})
    return messages


async def execute(root):
    frozen = verify(root)
    dump(root / 'STARTED.json', {'meta_self_edit_then_equal_task_budget': True})
    m1, t2 = (Snapshot.load(root/'snapshots'/f'{s}.json') for s in ['M1', 'T2'])
    baseline = loop.checked_evaluate(root, t2, 'T2', 'learning')
    by_id = {r['id']: r for r in baseline}
    cases = read(root/'cases.sealed.json')
    visible = [c for c in cases if c['split'] == 'learning' and
               (c['mode'] == 'function_boundary' or c['id'] == '5abef05f5542993fe9a41dab')]
    evidence = [{'case_id': c['id'], 'question': c['task']['question'], 'context': c['task']['context'],
        'draft': c['draft'], 'observed': by_id[c['id']], 'expected': c['task']['expected'], 'provenance': c['mode']}
        for c in visible]
    dump(root/'meta-visible-learning.json', evidence)
    feedback = {'previous_meta_change': read(RECOVERY/'versions/M1/change.json'),
        'previous_task_change': read(PRIOR/'versions/T2/change.json'),
        'previous_task_diff': (PRIOR/'versions/T2/change.diff').read_text(),
        'learning_results': baseline,
        'instruction': 'Use the actual failing examples and preserve successful behavior. Develop a reusable repair; all cases here are now learning. Your first earlier self-edit yielded a repeated Task patch. This round gives each Task arm exactly one repair attempt.'}
    dump(root/'shared-learning-feedback.json', feedback)
    key = os.environ.get('MATPOOL_API_KEY') or getpass.getpass('Matpool API key (not saved): ')
    client = AsyncOpenAI(api_key=key, base_url='https://token.matpool.com/v1', max_retries=0, timeout=150)
    api = BudgetClient(client, root, frozen['protocol'])
    m2, self_error = None, None
    messages = messages_for(root, 'self-M2', m1, 'self', loop.source_of(m1, loop.META_PATH),
        [{k:v for k,v in e.items() if k != 'context'} for e in evidence], feedback)
    raw = await api.call('self-M2', messages, 4500)
    response = decode(raw)
    dump(root/'self-M2.raw.json', response)
    try:
        assert isinstance(response.get('reason'), str) and isinstance(response.get('source'), str), 'Complete policy source required'
        m2 = commit(root, m1, loop.META_PATH, {'reason': response['reason'], 'edits': [
            {'old': loop.source_of(m1, loop.META_PATH), 'new': response['source']}]}, 'M2', 'meta')
        assert m2.id != m1.id, 'Self-edit made no change'
    except Exception as error:
        self_error = {'type': type(error).__name__, 'error': str(error)}
        dump(root/'self-M2.rejected.json', self_error)
    arms = []
    for label, meta in [('fixed-M1', m1), ('recursive-M2', m2)]:
        if meta is None:
            arms.append({'arm': label, 'valid': False, 'error': self_error})
            continue
        messages = messages_for(root, label, meta, 'task', target_excerpt(loop.source_of(t2, loop.TASK_PATH)), evidence, feedback)
        raw = await api.call('task-'+label, messages, 6500)
        reply = decode(raw)
        dump(root/(label+'.raw.json'), reply)
        try:
            child = commit(root, t2, loop.TASK_PATH, reply, label, 'task')
            rows = loop.checked_evaluate(root, child, label, 'learning')
            comparison = loop.compare(baseline, rows)
            arms.append({'arm': label, 'valid': True, 'meta_snapshot': meta.id,
                'task_snapshot': child.id, 'comparison': comparison, 'adopt_task_on_learning': loop.acceptable(comparison)})
        except Exception as error:
            arms.append({'arm': label, 'valid': False, 'error': {'type': type(error).__name__, 'error': str(error)}})
        dump(root/(label+'.learning-decision.json'), arms[-1])
    paired = None
    if all(a['valid'] for a in arms):
        paired = loop.compare(read(root/'evaluations/fixed-M1-learning.json'), read(root/'evaluations/recursive-M2-learning.json'))
    selection = {'arms': arms, 'paired_learning': paired,
        'meta_promoted_on_learning': bool(paired and loop.acceptable(paired) and arms[1]['adopt_task_on_learning']),
        'final_not_yet_revealed': True}
    dump(root/'selection.before-final.json', selection)
    final_base = loop.checked_evaluate(root, t2, 'T2', 'final')
    finals = []
    for arm in arms:
        if arm['valid']:
            label = arm['arm']
            rows = loop.checked_evaluate(root, Snapshot.load(root/'snapshots'/(label+'.json')), label, 'final')
            finals.append({'arm': label, 'comparison_to_T2': loop.compare(final_base, rows)})
    dump(root/'summary.json', {**selection, 'final_not_yet_revealed': False, 'finals': finals,
        'api_requests': api.calls, 'tokens': api.tokens, 'repository_default_deployed': False,
        'comparison': 'Equal Task repair attempts and identical evidence/feedback. Recursive arm has one extra self-edit API call; one run, not replicated strategy superiority.'})
    print(json.dumps(read(root/'summary.json'), ensure_ascii=False, indent=2))


def audit(root):
    frozen = verify(root)
    rebuilt = {}
    cases = read(root/'cases.sealed.json')
    for path in sorted((root/'versions').glob('*/change.json')):
        change = read(path)
        label = path.parent.name
        parent_label = 'M1' if change['subject'] == 'meta' else 'T2'
        parent = Snapshot.load(root/'snapshots'/(parent_label+'.json'))
        child = Snapshot.load(root/'snapshots'/(label+'.json'))
        source = loop.source_of(parent, change['path'])
        if change['subject'] == 'meta':
            raw = read(root/'self-M2.raw.json')
            reply = {'reason': raw['reason'], 'edits': [{'old': source, 'new': raw['source']}]}
        else:
            reply = read(root/(label+'.raw.json'))
        after = apply_edits(source, reply)
        assert change['model_reason'] == reply['reason'] and change['source_sha256'] == digest(after.encode())
        assert after == loop.source_of(child, change['path']) == (path.parent/change['path']).read_text()
        assert child.parent_id == parent.id
        validate(after, change['subject'], source)
        with parent.check_out() as checkout:
            (checkout/change['path']).write_text(after)
            assert parent.commit(checkout).id == child.id
        patch = ''.join(difflib.unified_diff(source.splitlines(True), after.splitlines(True), fromfile=parent.id+'/'+change['path'], tofile=child.id+'/'+change['path']))
        assert patch == (path.parent/'change.diff').read_text()
        rebuilt[label] = change
    evaluations = {}
    breakdown = {}
    with tempfile.TemporaryDirectory(prefix='role-replay-') as folder:
        temporary = Path(folder)
        (temporary/'cases.sealed.json').write_bytes((root/'cases.sealed.json').read_bytes())
        for path in sorted((root/'evaluations').glob('*.json')):
            label, split = path.stem.rsplit('-',1)
            rows = loop.checked_evaluate(temporary, Snapshot.load(root/'snapshots'/(label+'.json')), label, split)
            assert rows == read(path), path
            evaluations[path.name] = digest(rows)
            totals = {}
            by_id = {c['id']: c for c in cases}
            for row in rows:
                c = by_id[row['id']]
                category = c.get('mechanism', c['mode'])
                value = totals.setdefault(category, {'n':0,'correct':0})
                value['n'] += 1; value['correct'] += row['exact_match']
            breakdown[path.name] = totals
    requests, receipts = [], []
    for path in sorted((root/'api').glob('*.request.json')):
        request = read(path)
        phase = path.stem.split('-',1)[1].removesuffix('.request')
        label = phase.removeprefix('task-')
        inputs = read(root/'policy-inputs'/(label+'.json'))
        meta = Snapshot.load(root/'snapshots'/('M2.json' if label == 'recursive-M2' else 'M1.json'))
        with tempfile.TemporaryDirectory(prefix='policy-replay-') as folder:
            fresh = Path(folder)
            messages = messages_for(fresh, label, meta, inputs['mode'], inputs['target_source'], inputs['evidence'], inputs['feedback'])
        assert messages == request['messages']
        activation = read(root/'activations'/(label+'.json'))
        assert activation['messages_sha256'] == digest(messages) and activation['meta_snapshot'] == meta.id
        assert activation['policy_sha256'] == digest(loop.source_of(meta,loop.META_PATH).encode())
        content = json.dumps(messages,ensure_ascii=False)
        for marker in [c['id'] for c in cases if c['split']=='final'] + ['Silver Lantern','Amber Harbor','Ada Quinn','Bram Frost','Velvet Horizon','Ivory Orchard','Celia North','Dorian West']:
            assert marker not in content, (label,marker)
        receipt = read(path.with_name(path.name.replace('.request.','.receipt.')))
        raw_path = root/('self-M2.raw.json' if label=='self-M2' else label+'.raw.json')
        assert decode(receipt['response']['choices'][0]['message']['content']) == read(raw_path)
        requests.append(label); receipts.append(receipt)
    assert read(root/'policy-inputs/fixed-M1.json')['feedback'] == read(root/'policy-inputs/recursive-M2.json')['feedback']
    for key in ['target_source','evidence']:
        assert read(root/'policy-inputs/fixed-M1.json')[key] == read(root/'policy-inputs/recursive-M2.json')[key]
    baseline=read(root/'evaluations/T2-learning.json')
    selected=read(root/'selection.before-final.json')
    for arm in selected['arms']:
        if arm['valid']:
            comparison=loop.compare(baseline,read(root/'evaluations'/(arm['arm']+'-learning.json')))
            assert comparison==arm['comparison'] and loop.acceptable(comparison)==arm['adopt_task_on_learning']
    if selected['paired_learning']:
        paired=loop.compare(read(root/'evaluations/fixed-M1-learning.json'),read(root/'evaluations/recursive-M2-learning.json'))
        assert selected['paired_learning']==paired
        assert selected['meta_promoted_on_learning']==bool(loop.acceptable(paired) and selected['arms'][1]['adopt_task_on_learning'])
    totals={key:sum((r['response'].get('usage') or {}).get(key,0) for r in receipts) for key in ['prompt_tokens','completion_tokens','total_tokens','prompt_cache_hit_tokens']}
    summary=read(root/'summary.json')
    assert summary['tokens']==totals['total_tokens'] and summary['api_requests']==len(receipts)<=3
    return {'status':'PASS','audit_api_requests':0,'driver_sha256':digest(Path(__file__).read_bytes()),
        'reconstructed_model_changes':rebuilt,'replayed_evaluations':evaluations,'breakdown':breakdown,
        'reconstructed_policy_requests':requests,'same_task_parent_evidence_feedback_verified':True,
        'final_exclusive_marker_check':'PASS; synthetic checks withheld from this run only',
        'usage':totals,'provider_seconds':sum(r['seconds'] for r in receipts),
        'models':sorted({r['response']['model'] for r in receipts})}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','execute','audit'])
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.action=='prepare': prepare(args.run)
    elif args.action=='execute': asyncio.run(execute(args.run))
    else:
        result=audit(args.run)
        dump(args.output,result)
        print(json.dumps({'status':result['status'],'replayed':len(result['replayed_evaluations']),'api_requests':0}))
