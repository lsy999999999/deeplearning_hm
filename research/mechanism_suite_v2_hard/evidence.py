"""Evidence access boundaries shared by all hard-suite experiment arms."""
from .validate_hard_suite import apply, correct

ARMS = {'Full', 'A3_no_intervention', 'A4_no_trace'}


def share_output_strings(value):
    """Losslessly share repeated long outputs instead of repeating them 60 times."""
    texts={};index={}
    def encoded(text):
        if not isinstance(text,str) or len(text)<64:return text
        if text not in index:
            key='t'+str(len(index));index[text]=key;texts[key]=text
        return {'text_id':index[text]}
    for step in value.get('execution_trace',[]):
        for field in ('before','after'):step[field]=[encoded(s) for s in step[field]]
    for rid,outputs in value.get('single_rule_disabled',{}).items():
        value['single_rule_disabled'][rid]=[encoded(s) for s in outputs]
    for pair in value.get('pair_interventions',[]):
        for outcome in pair['outcomes']:outcome['outputs']=[encoded(s) for s in outcome['outputs']]
    if texts:
        value['output_texts']=texts
        value['evidence_encoding']='In output arrays, {text_id: ID} refers to output_texts[ID]. All original text is retained exactly.'
    return value


def evidence(unit, arm):
    if arm not in ARMS:
        raise ValueError('Unknown arm')
    rows=[r for r in unit['rows'] if r['visibility']=='visible']
    parent=apply(unit['parent_code'],rows)
    candidate=apply(unit['candidate_code'],rows)
    ids=candidate['rule_ids']
    pc=correct(parent['outputs'],rows)
    cc=correct(candidate['outputs'],rows)
    result={'parent_code':unit['parent_code'],'candidate_code':unit['candidate_code'],
            'rule_ids':ids,'examples':[{'question':r['question'],'context':r['context'],
                'draft':r['draft'],'parent_output':p,'candidate_output':c,
                'parent_correct':p0,'candidate_correct':c0}
                for r,p,c,p0,c0 in zip(rows,parent['outputs'],candidate['outputs'],pc,cc)]}
    if arm!='A4_no_trace':
        before=[r['draft'] for r in rows]
        result['execution_trace']=[]
        for i,rid in enumerate(ids):
            after=apply(unit['candidate_code'],rows,ids[i+1:])['outputs']
            result['execution_trace'].append({'rule_id':rid,'before':before,'after':after})
            before=after
    if arm!='A3_no_intervention':
        # Full factorial pair outcomes; no trace fields are attached to A4.
        result['single_rule_disabled']={rid:apply(unit['candidate_code'],rows,[rid])['outputs'] for rid in ids}
        result['pair_interventions']=[]
        for i,left in enumerate(ids):
            for right in ids[i+1:]:
                result['pair_interventions'].append({'rule_ids':[left,right], 'outcomes':[
                    {'left_on':a,'right_on':b,'outputs':apply(unit['candidate_code'],rows,
                        ([left] if not a else [])+([right] if not b else []))['outputs']}
                    for a,b in [(False,False),(True,False),(False,True),(True,True)]]})
    return share_output_strings(result)
