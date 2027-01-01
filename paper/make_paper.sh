#!/bin/bash
# Rebuild CSVs from run records, generate and execute both notebooks top to bottom, export HTML.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/noahh/frontier_testbed/env/bin/python}
[ -d /dev/shm/zerop_master/tmp ] && export TMPDIR=${TMPDIR:-/dev/shm/zerop_master/tmp}
export MPLBACKEND=Agg; $PY build_data.py
$PY nm_tables.py || echo "nm_tables.py failed: the committed tables are used"
$PY make_notebooks.py; unset MPLBACKEND   # inline backend: figures must appear in the notebooks and the HTML
for nb in paper extended_data supplement; do
  $PY -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 $nb.ipynb
  $PY -m jupyter nbconvert --to html $nb.ipynb --output-dir html
done
$PY typeset.py   # Nature layout: pdf/paper.pdf, pdf/extended_data.pdf, pdf/supplement.pdf
echo "paper built: paper/pdf/ (Nature layout), paper/html/"
