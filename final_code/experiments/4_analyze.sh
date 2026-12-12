#!/usr/bin/env bash
# Evaluate the trained policies and write the result tables used in the report.
#   results/analysis_s01234/          studies 0 + 1 (summary.md, report.html, CSVs)
#   results/stage100_analysis_s01234/ studies 2 + 3 (incl. D1 / D1+escape in context 1)
# Final policy: 100 episodes per context and mode on layouts 5000-5099; learning curves from
# the checkpoints; training-time counters (cup hits, takeovers, ...) from W&B.
# Needs all runs of 1_train_study1.sh and 2_train_study2.sh. About 1-2 h.
# Without a W&B login add --no_wandb (the training-time tables are then left out).
#
# The shipped results/ folders already hold the output of this script for our runs.
# To only rebuild the tables / report from those CSVs (seconds, no checkpoints needed):
#   python analyze.py --from_dir results/analysis_s01234
#   python analyze.py --from_dir results/stage100_analysis_s01234 --sweep stage100
set -e
cd "$(dirname "$0")"
python analyze.py --sweep sweep --seeds 0 1 2 3 4 "$@"
python analyze.py --sweep stage100 --seeds 0 1 2 3 4 --ckpt_every 5000 --curve_episodes 20 "$@"
