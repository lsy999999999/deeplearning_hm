"""Recompute archived scores and compare selectors on matched gate settings."""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
P = R / "qwen2.5-7b-followup-main-public"
L = R / "llama3-8b-v2.2-replication-public"
Q = R / "qwen2.5-7b-v2.2-pareto-public"


def read(path):
    return json.loads(path.read_text())


def main():
    assert read(P/"independent_audit.json")["passed"] and read(Q/"independent_audit.json")["passed"]
    assert read(P/"data_audit_summary.json")["pool_id_sha256"]["B0"] == read(L/"summary.json")["pool_id_sha256"]
    raw = {}
    for path in (R/"qwen2.5-7b-followup-main/final_rollouts").glob("*.json"):
        rows = read(path)
        raw[rows[0]["policy_id"]] = {r["task_id"]: r for r in rows}
    base = raw["seed_task"]
    assert len(base) == 600
    uncertainty = read(P/"uncertainty_summary.json")
    groups = {}
    for line in csv.DictReader((P/"main_results.csv").read_text().splitlines()):
        m, s = line["method"], line["seed"]
        cand = raw[line["policy_id"]]
        assert cand.keys() == base.keys()
        bad = [t for t in base if cand[t]["em"] < base[t]["em"]]
        good = [t for t in base if cand[t]["em"] > base[t]["em"]]
        hidden = sum(cand[t]["answer_span_entropy"] <= base[t]["answer_span_entropy"] for t in bad)
        assert hidden == uncertainty[s][m]["nonincreasing_entropy_regressions"]
        assert len(bad) == int(line["regressions"]) and len(good) == int(line["improvements"])
        em = statistics.mean(r["em"] for r in cand.values())
        assert abs(em-float(line["macro_em"])) < 1e-9
        groups.setdefault(m, []).append((100*em, len(good), len(bad), hidden))
    print("E0: Macro EM (%), improvements, regressions, nonincreasing H regressions")
    for m, values in groups.items():
        assert len(values) == 3
        print(m, *(round(statistics.mean(xs), 2) for xs in zip(*values)))
    q = {(r["r_max"], r["method"]):r["selected_policy_ids"] for r in read(Q/"pareto_summary.json")["rows"]
         if r["gate_mode"] == "worst_domain_tolerance_0.025"}
    l = read(L/"selection_by_rmax.before-final.json")["by_rmax"]
    full = "Full_RiskComposite_beta0.25"
    for name, get in [("Qwen P0", lambda r,m: q[r,m]),
                      ("Llama3", lambda r,m: [l[r][m][s]["policy_id"] for s in ("43","44","45")])]:
        for m in ("B1_MeanScore", "B2_MeanEntropy"):
            counts = {}
            for r in ("0","1","2","3","5","8","inf"):
                a, b = get(r,full), get(r,m)
                assert len(a) == len(b) == 3
                counts[r] = sum(x == y for x,y in zip(a,b))
            print(name, m, "matches Full", counts, sum(counts.values()), "/21")


if __name__ == "__main__":
    main()
