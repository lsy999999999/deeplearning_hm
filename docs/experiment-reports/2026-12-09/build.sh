#!/usr/bin/env bash
set -euo pipefail
report_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xelatex_bin="${XELATEX:-xelatex}"
for name in main ablations; do
  (
    cd "$report_root/$name"
    "$xelatex_bin" -no-shell-escape -interaction=nonstopmode -halt-on-error report.tex > build.log 2>&1
    "$xelatex_bin" -no-shell-escape -interaction=nonstopmode -halt-on-error report.tex >> build.log 2>&1
  )
done
