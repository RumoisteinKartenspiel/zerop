#!/bin/bash
# Rebuild CSVs from run records, generate and execute both notebooks top to bottom, export HTML.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/noahh/frontier_testbed/env/bin/python}
export MPLBACKEND=Agg TMPDIR=${TMPDIR:-/dev/shm/zerop_master/tmp}
$PY build_data.py
$PY make_notebooks.py
for nb in paper extended_data supplement; do
  $PY -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 $nb.ipynb
  $PY -m jupyter nbconvert --to html $nb.ipynb --output-dir html
done
echo "paper built: paper/html/paper.html, paper/html/supplement.html"
