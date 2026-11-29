"""Rebuild the frozen conservative-repair run without any provider calls."""
import argparse
import asyncio
import contextlib
import io
import json
import shutil
import tempfile
from pathlib import Path

from repair_upstream_truncation import PARENT, execute, verify
from run_upstream_diagnosis import ROOT, digest, dump


def audit(run):
    frozen = verify(run)
    # Verify the imported replay/scoring implementation without requiring the
    # previous run's untracked, Python-version-specific bytecode caches.
    original_freeze = json.loads((PARENT / "freeze.json").read_text())
    if digest((ROOT / "scripts/run_upstream_diagnosis.py").read_bytes()) != original_freeze["driver_sha256"]:
        raise ValueError("Imported replay driver changed")
    for name, sha in original_freeze["controller_files"].items():
        if digest((ROOT / name).read_bytes()) != sha:
            raise ValueError("Imported controller/scorer changed: " + name)
    generated = ["STARTED.json", "repair.diff", "candidate/middleware/answer_normalizer.py",
                 "recorded-results.json", "constructed-results.json", "reference-results.json",
                 "previous-failure-result.json", "summary.json"]
    if not (run / "reference-results.json").exists():
        generated.remove("reference-results.json")
    with tempfile.TemporaryDirectory(prefix="conservative-replay-") as directory:
        rebuilt = Path(directory) / "run"
        rebuilt.mkdir()
        for name in ["freeze.json", *frozen["files"]]:
            shutil.copyfile(run / name, rebuilt / name)
        with contextlib.redirect_stdout(io.StringIO()):
            asyncio.run(execute(rebuilt))
        for name in generated:
            if (rebuilt / name).read_bytes() != (run / name).read_bytes():
                raise ValueError("Independent replay differs: " + name)
    results = json.loads((run / "summary.json").read_text())
    assert not results["general_adoption_allowed"], "Do not erase the constructed regression"
    return {"api_requests": 0, "audit_driver_sha256": digest(Path(__file__).read_bytes()),
            "frozen_inputs_verified": True,
            "reproduced_files": {name: digest((run / name).read_bytes()) for name in generated},
            "constructed_regression_preserved": results["constructed_B_to_E"]["regressions"],
            "scope": "Same frozen inputs, fresh module loading and candidate creation; not new research samples"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked = audit(args.run)
    dump(args.output, checked)
    print(json.dumps({"reproduced_files": len(checked["reproduced_files"]), "api_requests": 0}))
