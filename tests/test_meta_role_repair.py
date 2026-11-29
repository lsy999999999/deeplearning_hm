"""The next round may repair the model's old helper without widening other code."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_meta_role_repair as role
sys.path.pop(0)


def test_role_helper_from_previous_model_is_editable_but_other_code_is_fixed():
    original = '''import re

def _name_for_role_in_conjunction(text, context, question):
    return text

def _deterministic_rescues(context, question, text):
    return text

def before_final(answer, ctx):
    return getattr(ctx, "answer", answer)
'''
    revised = original.replace('    return text\n\ndef _deterministic', '    return None\n\ndef _deterministic')
    role.validate(revised, 'task', original)
    with pytest.raises(ValueError, match='outside deterministic repair scope'):
        role.validate(revised.replace('return getattr(ctx, "answer", answer)', 'return getattr(ctx, "answer", answer) + ""'), 'task', original)
    with pytest.raises(ValueError, match='introduced'):
        role.validate(revised.replace('return None', 'return open("hidden").read()'), 'task', original)
    assert '_name_for_role_in_conjunction' not in role.loop.HELPERS
