from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "audit_course_study.py"
spec = importlib.util.spec_from_file_location("audit_course_study", MODULE_PATH)
audit = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules[spec.name] = audit
spec.loader.exec_module(audit)


def _write_manifest(path: Path, final_ids, dev_ids, seed=20261202):
    payload = {
        "sampling_seed": seed,
        "pools": {
            "train_task": [f"train-{i}" for i in range(3)],
            "train_meta_probe": [f"meta-{i}" for i in range(2)],
            "dev_task": dev_ids,
            "dev_meta_probe": [f"probe-{i}" for i in range(2)],
            "final": final_ids,
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_manifest_disjoint_passes(tmp_path):
    manifest = tmp_path / "DATA_MANIFEST.json"
    _write_manifest(manifest, ["final-1", "final-2"], ["dev-1", "dev-2"])
    checks, parsed = audit.check_manifest(tmp_path, manifest)
    by_name = {c.name: c for c in checks}
    assert parsed is not None
    assert by_name["final_leak_pools"].status == audit.PASS
    assert by_name["pool_disjoint"].status == audit.PASS
    assert by_name["sampling_seed"].status == audit.PASS


def test_manifest_leak_is_failure(tmp_path):
    manifest = tmp_path / "DATA_MANIFEST.json"
    _write_manifest(manifest, ["final-1", "dev-1"], ["dev-1", "dev-2"])
    checks, _ = audit.check_manifest(tmp_path, manifest)
    by_name = {c.name: c for c in checks}
    assert by_name["final_leak_pools"].status == audit.FAIL
    assert by_name["pool_disjoint"].status == audit.FAIL


def test_manifest_missing_is_skip_not_pass(tmp_path):
    checks, parsed = audit.check_manifest(tmp_path, tmp_path / "missing.json")
    assert parsed is None
    assert checks[0].status == audit.SKIP


def test_secret_scan_detects_key_and_ignores_env_example(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "bad.py").write_text("KEY = 'sk-" + "a" * 24 + "'", encoding="utf-8")
    (tmp_path / ".env.example").write_text("KEY=sk-" + "b" * 24, encoding="utf-8")
    checks = audit.check_secrets(tmp_path)
    assert checks[0].status == audit.FAIL
    assert any("bad.py" in item for item in checks[0].evidence)
    assert all(".env.example" not in item for item in checks[0].evidence)


def test_readme_missing_entry_path_fails(tmp_path):
    (tmp_path / "README.md").write_text(
        "```bash\npython scripts/does_not_exist.py\n```\n", encoding="utf-8"
    )
    checks = audit.check_readme(tmp_path, run=False)
    by_name = {c.name: c for c in checks}
    assert by_name["readme_paths"].status == audit.FAIL
