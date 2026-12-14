#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TEXMFHOME="$PWD/.texmf:$HOME/Library/texmf"
mkdir -p build
for round in 1 2; do
  xelatex -no-shell-escape -halt-on-error -interaction=nonstopmode -output-directory=build marked.tex > "build/run$round.txt" || { tail -20 "build/run$round.txt"; exit 1; }
done
cp build/marked.pdf marked.pdf
tail -5 build/run2.txt
