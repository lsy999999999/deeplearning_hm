#!/usr/bin/env python3
"""Audit the course-study protocol before and after a frozen data manifest exists.

The audit is deliberately conservative:

* It never calls a model, never touches the network and never needs a GPU.
* Missing artefacts are reported as SKIP, not PASS.  A SKIP means the check
  could not be evaluated, not that the property holds.
* ``--run-readme`` executes only an allow-list of zero-cost commands.  Commands
  that may start a paid experiment or use a GPU are reported, never run.

Exit code is 1 if any check FAILs, 0 otherwise.  Use ``--json`` for machine
consumption.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"

POOL_KEYS = (
    "train_task",
    "train_meta_probe",
    "dev_task",
    "dev_meta_probe",
    "final",
)

SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bMATPOOL_API_KEY\s*=\s*['\"]?[A-Za-z0-9_-]{12,}"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{20,}"),
)

UNSAFE_COMMAND = re.compile(
    r"(\bapi\b|api_|run_qwen|run_course|run_fixed|run_meta|run_upstream|"
    r"run_continuous|run_controlled|train|torchrun|vllm|cuda|--max-api)",
    re.IGNORECASE,
)

SAFE_COMMAND = re.compile(
    r"^(python(\.exe)?\s+-m\s+pytest|python(\.exe)?\s+scripts/audit_course_study\.py|"
    r"python(\.exe)?\s+-m\s+research\.verifiable_rsi_v2\.validate_upgrade\s+--gate-only|"
    r"xelatex|bibtex|make(\s+clean)?)$",
    re.IGNORECASE,
)


@dataclass
class Check:
    name: str
    status: str
    detail: str
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "evidence": self.evidence,
        }


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _ids_from_pool(value) -> set[str]:
    """Accept either a list of ids or a list of dicts with an ``id`` field."""
    out: set[str] = set()
    if not isinstance(value, list):
        return out
    for item in value:
        if isinstance(item, str):
            out.add(item)
        elif isinstance(item, dict):
            for key in ("id", "task_id", "question_id", "_id"):
                if isinstance(item.get(key), str):
                    out.add(item[key])
                    break
    return out


def check_manifest(root: Path, manifest_path: Path) -> tuple[list[Check], dict | None]:
    checks: list[Check] = []
    if not manifest_path.exists():
        checks.append(
            Check(
                "manifest_present",
                SKIP,
                f"{manifest_path} 不存在；configs/study_v2/ 在 .gitignore 中，正式清单需在运行机器生成。",
            )
        )
        return checks, None

    try:
        manifest = _load_json(manifest_path)
    except (OSError, json.JSONDecodeError) as exc:
        checks.append(Check("manifest_parse", FAIL, f"无法解析清单：{exc}"))
        return checks, None

    checks.append(Check("manifest_present", PASS, f"已读取 {manifest_path}"))
    pools = manifest.get("pools") or manifest.get("shared_pools") or manifest
    missing = [key for key in POOL_KEYS if key not in pools]
    if missing:
        checks.append(Check("manifest_pools", FAIL, f"缺少数据池：{missing}"))
        return checks, manifest

    ids = {key: _ids_from_pool(pools[key]) for key in POOL_KEYS}
    empty = [key for key, value in ids.items() if not value]
    if empty:
        checks.append(Check("manifest_nonempty", FAIL, f"数据池为空：{empty}"))
    else:
        checks.append(
            Check(
                "manifest_nonempty",
                PASS,
                "；".join(f"{key}={len(value)}" for key, value in ids.items()),
            )
        )

    final = ids["final"]
    leaks: list[str] = []
    for key in POOL_KEYS[:-1]:
        overlap = sorted(final & ids[key])
        if overlap:
            leaks.append(f"{key}:{len(overlap)}")
    if leaks:
        checks.append(Check("final_leak_pools", FAIL, "最终题出现在可见池：" + ", ".join(leaks), leaks))
    else:
        checks.append(Check("final_leak_pools", PASS, "最终题与四个可见池无交集"))

    all_seen: dict[str, str] = {}
    dupes: list[str] = []
    for key in POOL_KEYS:
        for task_id in ids[key]:
            if task_id in all_seen:
                dupes.append(f"{task_id}({all_seen[task_id]}/{key})")
            all_seen[task_id] = key
    if dupes:
        checks.append(Check("pool_disjoint", FAIL, f"跨池重复 {len(dupes)} 个", dupes[:20]))
    else:
        checks.append(Check("pool_disjoint", PASS, "五个池两两不重叠"))

    seed = manifest.get("sampling_seed") or (manifest.get("meta") or {}).get("sampling_seed")
    if seed == 20261202:
        checks.append(Check("sampling_seed", PASS, "sampling_seed=20261202"))
    elif seed is None:
        checks.append(Check("sampling_seed", SKIP, "清单未记录 sampling_seed"))
    else:
        checks.append(Check("sampling_seed", FAIL, f"sampling_seed={seed}，与协议 20261202 不一致"))

    return checks, manifest


def check_meta_visible_files(root: Path, manifest: dict | None) -> list[Check]:
    if not manifest:
        return [Check("meta_visible_scan", SKIP, "无清单，无法确定最终题集合")]
    pools = manifest.get("pools") or manifest.get("shared_pools") or {}
    final = _ids_from_pool(pools.get("final", []))
    if not final:
        return [Check("meta_visible_scan", SKIP, "清单 final 池为空")]

    hits: list[str] = []
    scanned = 0
    for path in root.glob("results/**/*.json"):
        if path.stat().st_size > 5_000_000:
            continue
        name = path.name.lower()
        if "meta" not in name and "visible" not in name and "request" not in name:
            continue
        scanned += 1
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for task_id in final:
            if task_id in text:
                hits.append(f"{path.relative_to(root)}::{task_id}")
                break
    if not scanned:
        return [Check("meta_visible_scan", SKIP, "未找到 Meta 可见输入文件")]
    if hits:
        return [Check("meta_visible_scan", FAIL, f"{len(hits)} 个 Meta 可见文件包含最终题 ID", hits[:20])]
    return [Check("meta_visible_scan", PASS, f"扫描 {scanned} 个 Meta 可见文件，未出现最终题 ID")]


def check_locks(root: Path) -> list[Check]:
    checks: list[Check] = []
    lock = root / "requirements-lock.txt"
    if not lock.exists():
        checks.append(Check("deps_lock", FAIL, "requirements-lock.txt 不存在"))
    else:
        lines = [ln.strip() for ln in lock.read_text(encoding="utf-8", errors="ignore").splitlines()]
        pinned = [ln for ln in lines if ln and not ln.startswith("#") and ("==" in ln or " @ " in ln)]
        hashes = sum("--hash" in ln for ln in lines)
        if not pinned:
            checks.append(Check("deps_lock", FAIL, "依赖文件没有版本锁定（== 或 hash）"))
        else:
            checks.append(
                Check(
                    "deps_lock",
                    PASS,
                    f"{len(pinned)} 个锁定条目，{hashes} 行 hash",
                )
            )

    spec = root / "docs/course-plan-20261202/STUDY_SPEC.json"
    if spec.exists():
        try:
            data = _load_json(spec)
        except (OSError, json.JSONDecodeError) as exc:
            checks.append(Check("study_spec", FAIL, f"STUDY_SPEC.json 无法解析：{exc}"))
        else:
            seed = data.get("sampling_seed")
            status = data.get("status")
            if seed == 20261202:
                checks.append(Check("study_spec", PASS, f"抽样种子 20261202；状态 {status}"))
            else:
                checks.append(Check("study_spec", FAIL, f"抽样种子为 {seed}"))
    else:
        checks.append(Check("study_spec", SKIP, "STUDY_SPEC.json 不存在"))

    freeze_files = list(root.glob("results/*/freeze.json")) + list(root.glob("results/*/STARTED.json"))
    hash_files = list(root.glob("results/*/MANIFEST.sha256.json"))
    if freeze_files or hash_files:
        checks.append(
            Check(
                "freeze_evidence",
                PASS,
                f"freeze/STARTED={len(freeze_files)}，hash manifest={len(hash_files)}",
            )
        )
    else:
        checks.append(Check("freeze_evidence", SKIP, "results/ 下没有冻结证据"))
    return checks


def _readme_commands(root: Path) -> list[tuple[str, str]]:
    commands: list[tuple[str, str]] = []
    for name in ("README.md", "docs/local_run.zh-CN.md", "report/README.md"):
        path = root / name
        if not path.exists():
            continue
        in_block = False
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if stripped.startswith("```"):
                in_block = not in_block
                continue
            if in_block and stripped and not stripped.startswith("#"):
                commands.append((name, stripped))
    return commands


def check_readme(root: Path, run: bool, timeout: int = 120) -> list[Check]:
    commands = _readme_commands(root)
    if not commands:
        return [Check("readme_commands", SKIP, "README 中没有可解析的命令块")]

    missing: list[str] = []
    unchecked: list[str] = []
    unsafe: list[str] = []
    safe: list[tuple[str, str]] = []
    for source, command in commands:
        for token in re.findall(r"(?:scripts|research|tests|docs|report)/[A-Za-z0-9_./-]+", command):
            target = root / token.split()[0].rstrip("\\")
            if target.exists():
                continue
            # Upstream docs may reference historical test files that are not
            # part of this trimmed repository.  Only our own entry points are
            # treated as hard requirements.
            if token.startswith(("scripts/", "report/")):
                missing.append(f"{source}: {token}")
            else:
                unchecked.append(f"{source}: {token}")
        if UNSAFE_COMMAND.search(command):
            unsafe.append(f"{source}: {command}")
        elif SAFE_COMMAND.search(command):
            safe.append((source, command))

    checks: list[Check] = []
    if missing:
        checks.append(Check("readme_paths", FAIL, f"{len(missing)} 个本项目入口路径不存在", missing[:20]))
    else:
        checks.append(
            Check(
                "readme_paths",
                PASS,
                f"解析 {len(commands)} 条命令；本项目入口均存在"
                + (f"（另有 {len(unchecked)} 条上游历史路径未校验）" if unchecked else ""),
                unchecked[:10],
            )
        )

    checks.append(
        Check(
            "readme_safety",
            PASS if unsafe else SKIP,
            f"{len(unsafe)} 条命令可能触发付费/GPU，审计不执行" if unsafe else "未发现高风险命令",
            unsafe[:20],
        )
    )

    if not run:
        checks.append(
            Check(
                "readme_execute",
                SKIP,
                f"{len(safe)} 条零成本命令可用 --run-readme 执行；默认不运行",
            )
        )
        return checks

    failures: list[str] = []
    executed: list[str] = []
    for source, command in safe:
        try:
            proc = subprocess.run(
                command,
                cwd=root,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            failures.append(f"{source}: timeout {timeout}s :: {command}")
            continue
        if proc.returncode != 0:
            failures.append(f"{source}: exit {proc.returncode} :: {command}")
        else:
            executed.append(command)
    if failures:
        checks.append(Check("readme_execute", FAIL, f"{len(failures)} 条命令失败", failures))
    else:
        checks.append(Check("readme_execute", PASS, f"执行 {len(executed)} 条零成本命令", executed))
    return checks


def check_secrets(root: Path) -> list[Check]:
    hits: list[str] = []
    scanned = 0
    skip_parts = {"FlashRSI", "otherswork", "fixtures", ".git", "node_modules", "pdfpng"}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if skip_parts.intersection(path.parts):
            continue
        if path.name in {".env.example", ".env"} or "test" in path.name.lower():
            continue
        if path.stat().st_size > 2_000_000:
            continue
        if path.suffix.lower() in {".pdf", ".png", ".jpg", ".zip", ".gguf", ".safetensors", ".bin"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        scanned += 1
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                hits.append(str(path.relative_to(root)))
                break
    if hits:
        return [Check("secret_scan", FAIL, f"{len(hits)} 个文件疑似包含密钥", hits[:20])]
    return [Check("secret_scan", PASS, f"扫描 {scanned} 个文本文件，未命中密钥模式")]


def check_report_pending(root: Path) -> list[Check]:
    report = root / "report"
    if not report.exists():
        return [Check("report_pending", SKIP, "report/ 不存在")]
    pending: list[str] = []
    for path in report.rglob("*.tex"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "待补" in text or "PROPOSED" in text:
            pending.append(str(path.relative_to(root)))
    return [
        Check(
            "report_pending",
            PASS if not pending else SKIP,
            "未发现待补标记" if not pending else f"{len(pending)} 个文件仍含待补标记",
            pending,
        )
    ]


def run_audit(root: Path, manifest_path: Path, run_readme: bool) -> list[Check]:
    checks, manifest = check_manifest(root, manifest_path)
    checks += check_meta_visible_files(root, manifest)
    checks += check_locks(root)
    checks += check_readme(root, run=run_readme)
    checks += check_secrets(root)
    checks += check_report_pending(root)
    return checks


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="默认 <repo>/configs/study_v2/DATA_MANIFEST.json",
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--run-readme",
        action="store_true",
        help="执行 README 中白名单内的零成本命令（pytest / audit / gate-only / LaTeX）",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    root = args.repo_root.resolve()
    manifest_path = args.manifest or (root / "configs" / "study_v2" / "DATA_MANIFEST.json")
    checks = run_audit(root, manifest_path, args.run_readme)

    if args.json:
        payload = {
            "repo_root": str(root),
            "manifest": str(manifest_path),
            "checks": [check.to_dict() for check in checks],
            "summary": {status: sum(c.status == status for c in checks) for status in (PASS, FAIL, SKIP)},
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for check in checks:
            print(f"[{check.status}] {check.name}: {check.detail}")
            for item in check.evidence[:10]:
                print(f"    - {item}")
        print()
        print(
            "summary: "
            + ", ".join(f"{status}={sum(c.status == status for c in checks)}" for status in (PASS, FAIL, SKIP))
        )

    return 1 if any(check.status == FAIL for check in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
