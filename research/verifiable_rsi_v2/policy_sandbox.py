"""Restricted pure policy language, run in isolated resource-limited subprocesses.

This deliberately supports no arbitrary modules, reflection, file or network APIs.
The worker never inherits MATPOOL_API_KEY. Candidate source is never rewritten.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys


class InvalidCandidate(ValueError):
    pass


SAFE_MODULES = {"re", "string", "math"}
SAFE_BUILTINS = {"str", "int", "float", "bool", "list", "dict", "tuple", "set", "len",
                 "min", "max", "sum", "abs", "sorted", "enumerate", "range", "zip",
                 "round", "any", "all", "isinstance", "reversed"}
BANNED_NAMES = {"open", "os", "sys", "subprocess", "eval", "exec", "__import__", "getattr",
                "setattr", "delattr", "globals", "locals", "vars", "dir", "type", "help",
                "input", "print", "compile", "breakpoint", "memoryview", "object", "super"}
BANNED_ATTRS = {"format", "format_map"}  # format strings can traverse Python internals.


def validate_source(code: str, kind="task"):
    if not isinstance(code, str) or len(code) > 30000:
        raise InvalidCandidate("Source must be a string <= 30000 characters")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise InvalidCandidate("Syntax error") from exc
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Await, ast.With,
                             ast.AsyncWith, ast.Global, ast.Nonlocal, ast.Delete,
                             ast.Yield, ast.YieldFrom)):
            raise InvalidCandidate("Unsupported syntax")
        if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in BANNED_NAMES):
            raise InvalidCandidate("Forbidden name")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in BANNED_ATTRS):
            raise InvalidCandidate("Forbidden attribute")
        if isinstance(node, ast.Import):
            if any(a.name not in SAFE_MODULES or (a.asname and a.asname.startswith("_")) for a in node.names):
                raise InvalidCandidate("Forbidden import")
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module not in SAFE_MODULES or any(a.name.startswith("_") or a.name == "*" for a in node.names):
                raise InvalidCandidate("Forbidden import")
        if isinstance(node, ast.FunctionDef):
            if node.name.startswith("_") or node.decorator_list:
                raise InvalidCandidate("Forbidden function/decorator")
            # Defaults are evaluated at load time; only literal defaults are supported.
            for default in node.args.defaults + [v for v in node.args.kw_defaults if v is not None]:
                try:
                    ast.literal_eval(default)
                except (ValueError, TypeError):
                    raise InvalidCandidate("Nonliteral default")
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, ast.Assign):
            if not all(isinstance(t, ast.Name) for t in node.targets):
                raise InvalidCandidate("Nonconstant module assignment")
            if any(isinstance(x, (ast.Call, ast.Attribute, ast.Subscript, ast.Lambda,
                                   ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp))
                   for x in ast.walk(node.value)):
                raise InvalidCandidate("Executable module assignment")
            continue
        raise InvalidCandidate("Unsupported module-level statement")
    functions = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    required = {"select_learning_cases", "build_proposal_messages", "build_repair_messages"}
    if kind == "meta" and not required <= functions:
        raise InvalidCandidate("Meta functions missing")
    return tree


# Only this trusted harness uses exec. Model code cannot access it or its builtins.
WORKER = r'''
import builtins, inspect, json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
data = json.load(sys.stdin)
allowed = {"re", "string", "math"}
def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name not in allowed or level:
        raise ValueError("Forbidden module")
    return builtins.__import__(name, globals, locals, fromlist, 0)
safe = {name: getattr(builtins, name) for name in data["builtins"]}
safe["__import__"] = safe_import
scope = {"__builtins__": safe}
try:
    exec(compile(data["source"], "<model-policy>", "exec"), scope, scope)
    if data["kind"] == "task":
        rules = scope.get("AUDIT_RULES")
        if not isinstance(rules, list) or len(rules) > data['max_rules']:
            raise ValueError("AUDIT_RULES exceeds the trusted rule limit")
        ids = []
        for rule in rules:
            if not isinstance(rule, tuple) or len(rule) != 2:
                raise ValueError("Rules must be (name, function) tuples")
            name, fn = rule
            if not isinstance(name, str) or not name or name in ids or not callable(fn):
                raise ValueError("Invalid/duplicate rule")
            sig = inspect.signature(fn)
            if len(sig.parameters) != 3 or any(p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in sig.parameters.values()):
                raise ValueError("Rule signature must have three positional arguments")
            ids.append(name)
        result = {"rule_ids": ids, "outputs": []}
        for row in data.get("rows", []):
            answer = row["answer"]
            for name, fn in rules:
                if name not in data.get("disabled_ids", []):
                    answer = fn(answer, row["question"], row["context"])
                    if not isinstance(answer, str) or len(answer) > 100000:
                        raise ValueError("Rule output must be bounded string")
            result["outputs"].append(answer)
    else:
        required = {"select_learning_cases": (1, 2), "build_proposal_messages": (3, 3), "build_repair_messages": (3, 3)}
        for name, bounds in required.items():
            fn = scope.get(name)
            if not callable(fn) or not bounds[0] <= len(inspect.signature(fn).parameters) <= bounds[1]:
                raise ValueError("Invalid Meta signature")
        result = scope[data["function"]](*data["args"]) if data.get("function") else {"valid": True}
    print(json.dumps({"ok": True, "result": result}, allow_nan=False))
except BaseException as exc:
    print(json.dumps({"ok": False, "error": type(exc).__name__}))
'''


def run_policy(code, kind="task", timeout=10, max_rules=4, **payload):
    if type(max_rules) is not int or not 1 <= max_rules <= 6:
        raise InvalidCandidate("Trusted rule limit must be between 1 and 6")
    validate_source(code, kind)
    request = {"source": code, "kind": kind, "builtins": sorted(SAFE_BUILTINS),
               "max_rules": max_rules, **payload}
    env = {"PATH": os.defpath, "LANG": "C.UTF-8"}
    try:
        proc = subprocess.run([sys.executable, "-I", "-c", WORKER],
                              input=json.dumps(request), capture_output=True, text=True,
                              timeout=min(timeout, 10), env=env)
        reply = json.loads(proc.stdout)
    except (subprocess.TimeoutExpired, ValueError) as exc:
        raise InvalidCandidate("Policy timeout or invalid worker output") from exc
    if proc.returncode or not reply.get("ok"):
        raise InvalidCandidate(reply.get("error", "Policy worker failed"))
    return reply["result"]


def apply_post_rules(code, rows, disabled_ids=(), *, max_rules=4):
    return run_policy(code, rows=rows, disabled_ids=list(disabled_ids), max_rules=max_rules)


def call_meta_policy(code, function, *args):
    if function not in {"select_learning_cases", "build_proposal_messages", "build_repair_messages"}:
        raise InvalidCandidate("Unknown Meta function")
    return run_policy(code, kind="meta", function=function, args=args)
