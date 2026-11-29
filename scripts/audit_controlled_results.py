"""Zero-API replay and post-hoc question paraphrases, kept outside study freeze."""
import argparse
import asyncio
import copy
import json
from pathlib import Path

from run_controlled_diagnosis import (
    check_freeze, diagnose, dump, evaluate_repair, index_response, sha,
)


async def audit(root):
    check_freeze(root)
    units = json.loads((root / "fixtures.sealed.json").read_text())
    diagnosis_receipt = json.loads((root / "diagnosis.receipt.json").read_text())
    repair_receipt = json.loads((root / "repair.receipt.json").read_text())
    predictions = index_response(diagnosis_receipt["response"]["choices"][0]["message"]["content"], [u["id"] for u in units])
    repair_text = repair_receipt["response"]["choices"][0]["message"]["content"]
    stored = json.loads((root / "repairs.evaluated.json").read_text())
    eligible = [uid for uid, row in stored.items() if row["accepted"]]
    repairs = index_response(repair_text, eligible)
    checks, stress = {}, {}
    for unit in units:
        uid = unit["id"]
        diagnosis = await diagnose(unit, predictions[uid], root)
        row = {"schema_valid": diagnosis["schema_valid"], "supported": bool(diagnosis["supported"])}
        if uid in repairs:
            replay = await evaluate_repair(unit, repairs[uid], root)
            row["same_selection"] = replay["accepted"] == stored[uid]["accepted"]
            row["same_heldout_comparison"] = replay["heldout_comparison"] == stored[uid]["heldout_comparison"]
            altered = copy.deepcopy(unit)
            # Added AFTER inspecting repairs: these are exposed development probes.
            question = ("Return the place name together with its state or country, without dropping either part."
                        if unit["kind"] == "harmful" else
                        "Return the entire institution or territory name without dropping any words.")
            altered["heldout"][0]["question"] = question
            probe = await evaluate_repair(altered, repairs[uid], root)
            stress[uid] = {"question": question, "comparison": probe["heldout_comparison"],
                           "outputs_D": probe["heldout_D"]["groups"][0]["report"]["variants"][-1]["cases"]}
        checks[uid] = row
    dump(root / "replay-and-posthoc-stress.json", {
        "kind": "posthoc_development_probe_not_blind_test", "api_requests": 0,
        "script_sha256": sha(Path(__file__)), "replay": checks, "paraphrases": stress,
        "note": "Same frozen repairs and answers; only harmful heldout question paraphrased after observing keyword guards. No repairs changed or retried."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    asyncio.run(audit(parser.parse_args().root))
