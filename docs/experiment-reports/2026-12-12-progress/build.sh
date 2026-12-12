#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error report.tex > build.log 2>&1
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error report.tex >> build.log 2>&1
