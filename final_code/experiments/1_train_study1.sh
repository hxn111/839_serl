#!/usr/bin/env bash
# Studies 0 and 1: train every condition from scratch, 400k env steps, seeds 0-4.
#   a1 = A0 (penalty, no context)     b1 = B0 (shield, no context)
#   a2 = A1 (preference in reward)    b2 = B1 (context shield)
#   c1 = C1 (intervention)            c2 = C2 (intervention + takeover penalty)
# 30 runs, 4 at a time. Took 13.5 h on one RTX 5090 (about 1.5 h per run).
# Output: checkpoints/sweep/<cond>_s<seed>/, logs/sweep/, W&B project serl_dev.
# Safe to stop (Ctrl+C) and restart: finished runs are skipped.
set -e
cd "$(dirname "$0")"
python sweep.py --name sweep --conds a1 a2 b1 b2 c1 c2 --seeds 0 1 2 3 4 --env_steps 400000 --jobs 4 "$@"
