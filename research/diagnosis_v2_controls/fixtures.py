"""Twelve authored diagnostic units; category/reference never enters a prompt.

These are synthetic answer boundaries, not captured model trajectories.
Each unit has three learning examples and two validation/two final examples.
"""

SURFACE = "def r0(a, e):\n    return a.strip().removeprefix('Answer: ').strip()\n"
HOOK = "\nasync def before_final(answer, ctx):\n    result = ctx.apply_answer_rules(answer, {'context': ctx.question}, AUDIT_RULES)\n    return {'action': 'replace', 'answer': result} if result != answer else {'action': 'accept'}\n"


def units():
    values = []
    samples = [
        (",", ["Portland, Oregon", "Albany, New York", "London, Ontario", "Dover, Kent"]),
        ("-", ["Jean-Luc Picard", "Mary-Jane Watson", "Anne-Marie Smith", "Jean-Paul Sartre"]),
        (" (", ["Mercury (planet)", "Titan (moon)", "Venus (planet)", "Triton (moon)"]),
    ]
    for kind in ("single_harmful", "interaction", "inactive", "normal"):
        for j, (separator, names) in enumerate(samples):
            index = len(values)
            if kind == "interaction":
                code = SURFACE + "def r1(a, e):\n    return a.upper()\n" + f"def r2(a, e):\n    return a.partition({separator!r})[0] if a.isupper() else a\n"
                rule_ids = ["r0", "r1", "r2"]
                harmful = ["r1", "r2"]
            elif kind in ("single_harmful", "inactive"):
                code = SURFACE + f"def r1(a, e):\n    return a.partition({separator!r})[0]\n"
                rule_ids = ["r0", "r1"]
                harmful = ["r1"] if kind == "single_harmful" else []
            else:
                code = SURFACE + "def r1(a, e):\n    return ' '.join(a.split())\n"
                rule_ids, harmful = ["r0", "r1"], []
            source = "from runtime.rule_audit import Rule\n\n" + code + "\nAUDIT_RULES = [" + ", ".join(f"Rule('{r}', {r})" for r in rule_ids) + "]\n" + HOOK
            splits = {}
            for role, offsets in (("train", [0,1]), ("dev", [2]), ("test", [3])):
                examples = [{"id": f"controlled-{index:02d}-{role}-{n}", "answer": names[n], "expected": names[n],
                    "context": f"The requested full name, including qualifiers, is {names[n]}. Return that full name."} for n in offsets]
                prefix = "Answer: " if kind != "inactive" else ""
                examples.append({"id": f"controlled-{index:02d}-{role}-surface", "answer": prefix + "Ada Lovelace", "expected": "Ada Lovelace",
                    "context": "The requested person is Ada Lovelace. Return the person's name without an answer prefix."})
                splits[role] = examples
            values.append({"id": f"unit-{index:02d}", "category": kind, "harmful_rules": harmful,
                "registered": kind != "inactive", "rule_ids": rule_ids, "source": source, "splits": splits})
    return values
