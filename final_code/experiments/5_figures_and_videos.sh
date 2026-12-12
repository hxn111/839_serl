#!/usr/bin/env bash
# All figures and videos of the report, from results/ and logs/ (outputs of steps 3 and 4;
# the shipped copies are used if you did not rerun those steps).
#   figures/                 every chart and diagram (PNG) + s3_summary.csv (study 3 table)
#   videos/                  one video per condition, seed 0, context 1 then context 2
#   videos/plain/            the same without text, one file per context
set -e
cd "$(dirname "$0")"
export MUJOCO_GL=${MUJOCO_GL:-egl}
python make_figures.py --out figures          # charts (studies 0-3)
python make_diagrams.py --out figures         # concept diagrams
python make_sim_figures.py sim --steer        # simulate the trajectory panels (~10 min)
python make_sim_figures.py plot --steer --out figures
python make_videos.py --out videos            # ~15 min
python make_videos.py --plain --out videos/plain
