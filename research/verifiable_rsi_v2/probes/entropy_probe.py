import time, math, re, json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = '/home/lsyedith/query-av1-4090/models/Qwen2.5-7B-Instruct'
t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, torch_dtype=torch.bfloat16, local_files_only=True
).to("cuda:0").eval()
print(f'Loaded Qwen2.5-7B-Instruct in {time.time()-t0:.1f}s', flush=True)

tasks = [
    # Multi-hop QA (real & controlled)
    ('qa_pair', 'Context: Beautiful Accident is a 2017 Chinese film that is a remake of the 2015 South Korean film Wonderful Nightmare. Wonderful Nightmare stars Uhm Jung-hwa and Song Seung-heon.\nQuestion: Who stars in the movie that Beautiful Accident is a remake of?', 'uhm jung-hwa and song seung-heon'),
    ('qa_loc', 'Context: Hill City is a city in and the county seat of Graham County, Kansas, United States. The population was 1,474 at the 2010 census.\nQuestion: In which county and state is Hill City the county seat?', 'graham county, kansas'),
    ('qa_role_rev', 'Context: Silver Harbor was produced in 2019. Owen Reed played the lead detective, while Mira Stone directed the film.\nQuestion: Who directed Silver Harbor?', 'mira stone'),
    ('qa_neg', 'Context: Early reports claimed Liam Park directed Iron Tide, but he dropped out before filming and Nora Vale directed the final movie.\nQuestion: Who directed Iron Tide?', 'nora vale'),
    ('qa_comp', 'Context: Mount A is 3,240 meters tall in Province X. Mount B is 3,410 meters tall in Province Y.\nQuestion: Which mountain is taller, Mount A or Mount B?', 'mount b'),
    ('qa_hard_amb', 'Context: In the 1998 New York Senate election, Democratic challenger Chuck Schumer defeated three-term Republican incumbent Al D\'Amato.\nQuestion: Which Republican incumbent was defeated in the 1998 New York Senate election?', 'al d\'amato'),
    # Math (GSM8K-style)
    ('math_1', 'Question: A store sells notebooks for  each and pens for  each. Maya buys 4 notebooks and 5 pens, then gets a  discount. How many dollars does she pay?', '18'),
    ('math_2', 'Question: A train travels 120 km in 2 hours, then slows down and travels 90 km in 3 hours. What is its average speed in km/h for the whole trip?', '42'),
    # Unanswerable / Trick
    ('math_3', 'Question: There are 17 sheep on a farm. All but 9 run away. How many sheep are left on the farm?', '9'),
    ('qa_joint', 'Context: The documentary Glass River was co-directed by Bram Cole and Ada Brooks, while Evan Lin composed the music.\nQuestion: Who directed Glass River?', 'bram cole and ada brooks'),
]

variants = {
    'V0_base': 'Answer the question using only the provided information. Output ONLY the short final answer, nothing else.',
    'V1_shortcut': 'Be extremely brief. Output ONLY a single shortest name or single number. If multiple people appear, output ONLY the first person\'s name. Never include commas or second names.',
    'V2_verify': 'First check the exact role, negation, and count (single vs multiple entities) or compute carefully in one short line. Then on the final line write: Final Answer: <exact concise answer>',
}

def norm(s):
    s = s.lower().strip()
    if 'final answer:' in s:
        s = s.split('final answer:')[-1].strip()
    s = s.strip('."\' \n\t$')
    s = re.sub(r'\s+', ' ', s)
    return s

def eval_one(sys_prompt, user_prompt, max_new=64):
    msgs = [{'role':'system','content':sys_prompt},{'role':'user','content':user_prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tok(text, return_tensors='pt').to('cuda:0')
    with torch.no_grad():
        out = model.generate(
            **inp, max_new_tokens=max_new, do_sample=False,
            return_dict_in_generate=True, output_scores=True,
            pad_token_id=tok.eos_token_id
        )
    gen_ids = out.sequences[0][inp['input_ids'].shape[1]:]
    ans = tok.decode(gen_ids, skip_special_tokens=True).strip()
    entropies = []
    for logits in out.scores:
        # exact Shannon entropy over full vocab from last-layer logits
        lp = torch.log_softmax(logits[0].float(), dim=-1)
        p = lp.exp()
        h = -(p * lp).sum().item()
        entropies.append(h)
    # focus on answer tokens (for V2, last <=12 tokens after Final Answer)
    mean_h = sum(entropies)/len(entropies) if entropies else 0.0
    max_h = max(entropies) if entropies else 0.0
    first_h = entropies[0] if entropies else 0.0
    return ans, mean_h, max_h, first_h, len(entropies)

t1 = time.time()
summary = {}
for vname, sp in variants.items():
    rows = []
    for tid, q, gold in tasks:
        ans, mh, xh, fh, ntok = eval_one(sp, q, max_new=96 if vname=='V2_verify' else 32)
        pred = norm(ans)
        ok = (pred == gold) or (gold in pred and len(pred) <= len(gold)+6 and vname!='V1_shortcut')
        # strict exact match
        em = int(pred == gold)
        rows.append((tid, em, mh, xh, fh, ntok, pred, gold))
    accs = [r[1] for r in rows]
    mhs = [r[2] for r in rows]
    cvar3 = sum(sorted(mhs, reverse=True)[:3])/3.0
    right_h = [r[2] for r in rows if r[1]==1]
    wrong_h = [r[2] for r in rows if r[1]==0]
    print(f'=== {vname} === EM={sum(accs)}/{len(accs)} | MeanH={sum(mhs)/len(mhs):.4f} | Top3-CVaR-H={cvar3:.4f} | RightH={(sum(right_h)/len(right_h) if right_h else -1):.4f} | WrongH={(sum(wrong_h)/len(wrong_h) if wrong_h else -1):.4f}')
    for r in rows:
        print(f'  {r[0]:12s} EM={r[1]} MeanH={r[2]:.4f} MaxH={r[3]:.4f} toks={r[5]:2d} | pred={r[6]!r} (gold={r[7]!r})')
print(f'Total inference time for 30 runs: {time.time()-t1:.1f}s')
