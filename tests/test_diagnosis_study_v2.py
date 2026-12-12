"""Research boundaries: no guessed facts, no promoted failed repairs."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_diagnosis_study_v2 import ask, select
from run_continuous_diagnosis import scores
from flashrsi.core import Task, Trajectory
from flashrsi.core.trajectory import Results


def arm(values):
    return {"usable": True, "em": sum(values)/len(values), "per_task": dict(enumerate(values))}


def test_failed_repair_stays_measured_but_cannot_win_selection():
    arms = {"A": arm([1,0,0,0]), "B": arm([0,1,1,0]), "D": arm([1,1,1,0])}
    assert select(arms, False) == {"base":"B", "gate_only":"A", "enhanced":"A"}
    assert select(arms, True)["enhanced"] == "D"
    arms["C"] = arm([1,1,0,0])
    assert select(arms, False)["enhanced"] == "C"


def test_unusable_and_tied_versions_never_count_as_improvements():
    arms = {"A": arm([1,0]), "B": arm([1,0]), "D": arm([1,1])}
    arms["D"]["usable"] = False
    assert set(select(arms, True).values()) == {"A"}


def test_prompt_budget_stops_before_worker_and_preserves_failure():
    saved = {}
    study = SimpleNamespace(a=SimpleNamespace(config=SimpleNamespace(diagnosis_max_chars=4)),
                            save=lambda name, value: saved.update({name:value}))
    result = asyncio.run(ask(study, "request", "too long"))
    assert result["status"] == "budget_stopped"
    assert saved["request.json"] == result


def test_report_reads_actual_config_and_keeps_budget_failure(tmp_path):
    import yaml
    from report_fixed_meta_case import report

    root = Path(__file__).resolve().parents[1]
    # The report requires a workspace path; isolate its ROOT for this fixture.
    import report_fixed_meta_case as exporter
    old_root = exporter.ROOT
    exporter.ROOT = tmp_path
    run = tmp_path / "new"
    run.mkdir()
    (run/"trajectories").mkdir()
    config = yaml.safe_load((root/"configs/fixed_meta_diagnosis_v2_20261129.yaml").read_text())
    (run/"config.yaml").write_text(yaml.safe_dump(config))
    (run/"error.json").write_text(json.dumps({"status":"error","error":"input character budget exceeded"}))
    try:
        report(run, tmp_path/"export")
    finally:
        exporter.ROOT = old_root
    text = (tmp_path/"export/REPORT_CN.md").read_text()
    assert "20261201" in text and "2600 token" in text
    assert "8000 token" not in text and "seed 20261129" not in text
    assert "input character budget exceeded" in text


def test_controlled_units_replay_actual_source_and_keep_reference_outside_evidence(tmp_path):
    import yaml
    from run_experiment import configured
    from run_controlled_diagnosis_v2 import FIXTURE, load_module, observed, task
    from run_continuous_diagnosis import Study
    from flashrsi import runner
    from flashrsi.agents import MiniAgent
    from flashrsi.algorithms.recursive_ca_rsi import RecursiveCARSI, _mechanism
    from flashrsi.benchmarks import HotpotQA

    units = load_module(FIXTURE).units()
    assert len(units) == 12
    assert all(sum(u['category'] == name for u in units) == 3 for name in ('single_harmful','interaction','inactive','normal'))
    unit = units[0]
    rows = [r for group in unit['splits'].values() for r in group]
    tasks = tuple(task(r) for r in rows)
    benchmark = HotpotQA({'mode':'context','scoring':'official'})
    benchmark._splits = {'train':tasks[:-2],'dev':tasks[-2:-1],'test':tasks[-1:]}
    benchmark._tasks_by_id = {t.task_id:t for t in tasks}
    root = Path(__file__).resolve().parents[1]
    config = configured(root/'configs/diagnosis_study_v2_20261129.yaml',{},require_key=False)
    a = RecursiveCARSI(config.algorithm,target=MiniAgent(config.agent),worker=MiniAgent(config.algorithm.worker),benchmark=benchmark)
    for name in ('trajectories','snapshots','working','cache'):
        (tmp_path/name).mkdir()
    study = Study(a,config,tmp_path)
    seed = a.target.snapshot
    cfg = yaml.safe_load(seed.files['agent.yaml'].content)
    cfg['middlewares'] = ['controlled']
    candidate = a._candidate(seed,{'agent.yaml':yaml.safe_dump(cfg),'middleware/controlled.py':unit['source']})
    fixture = tmp_path/'fixture.py'
    fixture.write_text(unit['source'])
    before = observed(a,seed,unit,unit['splits']['train'],'middleware/controlled.py',fixture,baseline=True)
    after = observed(a,candidate,unit,unit['splits']['train'],'middleware/controlled.py',fixture)
    cases,skipped = _mechanism.collect_cases(candidate,after,4,baseline=before,primary_metric='exact_match')
    assert len(cases) == 3 and not skipped
    assert cases[0]['selection']['observed_regression']
    request = {'case_id':cases[0]['id'],'disable':['r1'],'predicted_output':cases[0]['answer'],'claim':'removing the suffix loses the full name','falsified_if':'full name is not restored'}
    evidence = asyncio.run(_mechanism.audit(a,candidate,cases,[request],require_reproduction=True))
    check = evidence['groups'][0]['report']['hypotheses'][0]
    assert check['error_attribution_supported'] is True
    visible = json.dumps(_mechanism.visible_cases(cases),default=str)
    assert 'reference_harmful_rules' not in visible and 'single_harmful' not in visible
