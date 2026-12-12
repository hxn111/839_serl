#!/usr/bin/env bash
# Study 2: stage 1 (s1, 200k env steps, cup penalty only, context in the observation),
# then four fine-tunes of each seed's s1 policy, 100k env steps each, seeds 0-4:
#   s2b  = FA1 (preference in the reward)   s2s = FB1 (context shield)
#   s2c1 = FC1 (intervention)               s2c = FC2 (intervention + takeover penalty)
# A fine-tune starts as soon as the s1 run of its seed is done.
# About 1 h per s1 run and 0.5 h per fine-tune with 5 runs on one RTX 5090.
# Output: checkpoints/stage100/<cond>_s<seed>/, logs/stage100/, W&B runs stage100-<cond>_s<seed>.
#
# NOTE: checkpoints/stage100/*_s0 already holds the shipped seed-0 final checkpoints
# (with DONE files), so seed 0 is skipped. Delete checkpoints/stage100/ first to retrain it.
set -e
cd "$(dirname "$0")"
python sweep.py --name stage100 --conds s1 s2b s2s s2c1 s2c --seeds 0 1 2 3 4 \
    --s1_steps 200000 --s2_steps 100000 --jobs 5 "$@"
