#!/bin/sh
set -e
cd "$(dirname "$0")"
python3 make_figures.py
xelatex -interaction=nonstopmode -halt-on-error report.tex > build.log
xelatex -interaction=nonstopmode -halt-on-error report.tex > build.log
echo "report: $(pwd)/report.pdf"
