#!/usr/bin/env bash
# Reproduces every simulated result in results/ (no external data needed).
set -euo pipefail
cd "$(dirname "$0")"
export QUIET=1
SLIDE_SCALE=6 WOBBLE_SCALE=0 OUT_NAME=case_walk_slow.json    python3 -I src/check_known_answer.py
SLIDE_SCALE=6 WOBBLE_SCALE=1 OUT_NAME=case_walk_impacts.json python3 -I src/check_known_answer.py
for s in 1 3 10 20 40; do
  FIELD_SCALE=$s FINITE=1 OUT_NAME=sweep_f1_$s.json python3 -I src/check_known_answer.py
  FIELD_SCALE=$s FINITE=0 OUT_NAME=sweep_f0_$s.json python3 -I src/check_known_answer.py
done
for a in 5 15 30 45; do
  FIELD_SCALE=10 PATCH_MM=$a OUT_NAME=patch_$a.json python3 -I src/check_known_answer.py
done
python3 -I src/check_published.py
python3 -I src/dfaust_site_error.py --selftest
python3 -I src/make_figures.py
