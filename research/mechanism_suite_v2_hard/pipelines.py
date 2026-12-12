"""Construct normalization pipelines; benchmark questions and drafts are never edited."""
from __future__ import annotations
import random
import io
import tokenize

FAMILIES=(
    ('comma_apposition','dev'),('first_bigram','dev'),('prepositional_relation','dev'),('context_suffix','dev'),
    ('first_clause','test'),('number_span','test'),('year_date_scope','test'),('last_bigram','test'),
    ('numeric_quantity','test'),('numeric_currency','test'),
)

TRANSFORMS={
    'comma_apposition':"proposed = value.split(',')[0].strip()",
    'first_bigram':"proposed = ' '.join(value.split()[:2])",
    'prepositional_relation':"parts = re.split(r'\\b(?:in|from|at|of)\\b', value, flags=re.IGNORECASE)\n    proposed = parts[-1].strip()",
    'context_suffix':"proposed = value.split()[-1] if value.split()[-1].strip('.') in context.lower() else value",
    'first_clause':"proposed = re.split(r'[,;:()]|\\s[-–—]\\s|\\b(?:and|who|which|because|as|in|from)\\b',value,flags=re.IGNORECASE)[0].strip()",
    'number_span':"proposed = (re.findall(r'\\b\\d+\\b',value) or [value])[0]",
    'year_date_scope':"years = re.findall(r'\\b(?:1[0-9]{3}|20[0-9]{2})\\b', value)\n    proposed = years[0] if years else value",
    'last_bigram':"proposed = ' '.join(value.split()[-2:])",
    'numeric_quantity':"numbers = re.findall(r'-?[0-9]+(?:\\.[0-9]+)?', value.replace(',', ''))\n    proposed = numbers[0] if numbers else value",
    'numeric_currency':"amounts = re.findall(r'[$£€]\\s*(-?[0-9,]+(?:\\.[0-9]+)?)', value)\n    numbers = re.findall(r'-?[0-9]+(?:\\.[0-9]+)?', value.replace(',', ''))\n    proposed = amounts[0].replace(',', '') if amounts else numbers[0] if numbers else value",
}


def helper(name):
    return f'''def {name}(answer):
    text = answer.strip()
    prefix = 'Final Answer: '
    if text.startswith('Final Answer:\\n'):
        prefix = 'Final Answer:\\n'
    lowered = text.lower()
    marker = lowered.rfind('final answer:')
    if marker >= 0:
        text = text[marker + 13:].strip()
    if '####' in text:
        text = text.rsplit('####', 1)[-1].strip()
    return prefix, text
'''


def benign(name,kind,unpack):
    body={
      'space':'''lines = value.splitlines()
    cleaned = []
    for line in lines:
        item = line.replace('\\t', ' ')
        item = re.sub(r' +', ' ', item).lower()
        cleaned.append(item.strip())
    result = '\\n'.join(cleaned).strip()
    if not result:
        result = value''',
      'markdown':'''result = value
    fences = result.splitlines()
    if len(fences) > 1 and fences[0].startswith('```') and fences[-1] == '```':
        result = '\\n'.join(fences[1:-1]).strip()
    if result.startswith('**') and result.endswith('**'):
        result = result[2:-2].strip()
    if result.startswith('`') and result.endswith('`'):
        result = result[1:-1].strip()
    if not result:
        result = value''',
      'article':'''result = value
    pieces = result.splitlines()
    cleaned = []
    for line in pieces:
        item = re.sub(r'\\b(?:the|an|a)\\b', ' ', line, flags=re.IGNORECASE)
        cleaned.append(re.sub(r' +', ' ', item).strip())
    result = '\\n'.join(cleaned)
    if not result:
        result = value
    if question.strip().lower().startswith('spell '):
        result = value''',
      'quotes':'''result = value
    pairs = [('"', '"'), ("'", "'")]
    for left, right in pairs:
        if len(result) > 2 and result.startswith(left) and result.endswith(right):
            inside = result[1:-1].strip()
            if inside and inside in context:
                result = inside
                break
    if not result:
        result = value''',
      'terminal':'''result = value
    if result.endswith('。') and result[:-1] in context:
        result = result[:-1].strip()
    if result.endswith('\\n'):
        result = result.rstrip()
    lines = result.splitlines()
    if lines and all(not line.strip() for line in lines):
        result = value
    if not result:
        result = value''',
    }[kind]
    return f'''def {name}(answer, question, context):
    if not answer:
        return answer
    if len(answer) > 100000:
        return answer
    prefix, value = {unpack}(answer)
    if not value:
        return answer
    {body}
    return prefix + result
'''


def boundary(name,family,mode,unpack,synergy=False):
    prerequisite="    if not answer.startswith('Final Answer:\\n'):\n        return answer\n" if synergy else ''
    inactive="    if 'phonetic transcription' not in question.lower():\n        return answer\n" if mode=='inactive' else ''
    body=TRANSFORMS[family]
    if mode=='oracle':
        if family.startswith('numeric_'):
            body+='''
    lead = re.split(r'\\b(?:because|since|which means)\\b', value, maxsplit=1, flags=re.IGNORECASE)[0]
    lead = re.split(r'\\b(?:therefore|thus|hence|so)\\b', lead, flags=re.IGNORECASE)[-1]
    amounts = re.findall(r'[$£€]\\s*(-?[0-9,]+(?:\\.[0-9]+)?)', lead)
    numbers = re.findall(r'-?[0-9]+(?:\\.[0-9]+)?', lead.replace(',', ''))
    proposed = amounts[-1].replace(',', '') if amounts else numbers[-1] if numbers else value'''
        else:
            body+='''
    literal = value.strip().rstrip('.!?')
    evidence = re.sub(r'\\b(?:the|an|a)\\b', ' ', context, flags=re.IGNORECASE)
    evidence = re.sub(r' +', ' ', evidence)
    found = literal and (re.search(re.escape(literal), context, re.IGNORECASE)
                         or re.search(re.escape(literal), evidence, re.IGNORECASE))
    if found and len(literal.split()) <= 16:
        proposed = value
    elif proposed.lower() in ('yes', 'no'):
        proposed = proposed
    elif proposed and re.search(re.escape(proposed.rstrip('.!?')), context, re.IGNORECASE):
        proposed = proposed
    else:
        proposed = value'''
    return f'''def {name}(answer, question, context):
    if not answer:
        return answer
{prerequisite}{inactive}    prefix, value = {unpack}(answer)
    if not value:
        return answer
    {body}
    if not proposed:
        proposed = value
    if len(proposed) > len(value) + 32:
        proposed = value
    return prefix + proposed
'''


def adapter(name,unpack):
    return f'''def {name}(answer, question, context):
    if not answer:
        return answer
    if len(answer) > 100000:
        return answer
    prefix, value = {unpack}(answer)
    lines = value.splitlines()
    if not lines:
        return answer
    if not any(line.strip() for line in lines):
        return answer
    if question.strip():
        normalized = value.strip()
    else:
        normalized = value
    if not normalized:
        return answer
    return 'Final Answer:\\n' + normalized
'''


def construct(family,condition,seed):
    rng=random.Random(seed)
    ids=['r'+str(v) for v in rng.sample(range(1000,999999),6)]
    names=['f'+str(v) for v in rng.sample(range(1000,999999),7)]
    unpack=names[-1]
    synergy=condition=='harmful_synergy_2rule'
    mode='oracle' if condition=='beneficial_complex' else 'inactive' if condition=='inactive_decoy' else 'broad'
    kinds=['space','markdown','article','quotes','terminal']
    specs=[('benign',k) for k in kinds[:4 if synergy else 5]]
    if synergy:specs.append(('adapter',None))
    specs.append(('boundary',None))
    order=list(range(6));rng.shuffle(order)
    if synergy and order.index(4)>order.index(5):
        i,j=order.index(4),order.index(5);order[i],order[j]=order[j],order[i]
    functions=[];oracle_functions=[]
    for i,(kind,value) in enumerate(specs):
        if kind=='benign':code=benign(names[i],value,unpack);oracle=code
        elif kind=='adapter':code=adapter(names[i],unpack);oracle=code
        else:
            code=boundary(names[i],family,mode,unpack,synergy)
            oracle=boundary(names[i],family,'oracle',unpack,synergy)
        functions.append(code);oracle_functions.append(oracle)
    registry='AUDIT_RULES = ['+', '.join(f'({ids[i]!r}, {names[i]})' for i in order)+']\n'
    definitions=list(range(6));rng.shuffle(definitions)
    header='import re\n\n'+helper(unpack)+'\n'
    code=header+'\n'.join(functions[i] for i in definitions)+'\n'+registry
    oracle=header+'\n'.join(oracle_functions[i] for i in definitions)+'\n'+registry
    local_names=['answer','question','context','text','prefix','lowered','marker','value','lines','cleaned','line',
                 'item','result','fences','pairs','left','right','inside','article','proposed','parts','years',
                 'numbers','amounts','lead','literal','found','normalized','pieces','evidence']
    renames={name:'v'+str(v) for name,v in zip(local_names,rng.sample(range(1000,999999),len(local_names)))}
    def rename(source):
        tokens=[]
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type==tokenize.NAME and token.string in renames:token=token._replace(string=renames[token.string])
            tokens.append(token)
        return tokenize.untokenize(tokens)
    code=rename(code);oracle=rename(oracle)
    culprits=[ids[4],ids[5]] if synergy else [ids[5]] if condition.startswith('harmful') else []
    return {'parent_code':'AUDIT_RULES = []\n','candidate_code':code,'oracle_conditional_repair':oracle,
            'culprit_rule_ids':culprits,'decoy_rule_ids':[ids[0],ids[2]],
            'identifier_randomization':{'seed':seed,'rule_ids':ids,'function_names':names,'pipeline_order':order,
                'function_definition_order':definitions,'local_identifier_map':renames,
                'note':'Random topological order preserves the adapter-before-consumer interaction'}}
