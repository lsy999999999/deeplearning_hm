"""Run development then frozen holdout; leave the existing vLLM service untouched."""
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
for phase in ('dev','test'):
    subprocess.run([sys.executable,str(ROOT/'scripts/run_followup_mechanism_ablation.py'),'--phase',phase],cwd=ROOT,check=True)
print('ALL_MECHANISM_PHASES_COMPLETE',flush=True)
