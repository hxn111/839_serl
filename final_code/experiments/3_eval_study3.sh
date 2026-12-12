#!/usr/bin/env bash
# Study 3: deployment-time layers on the frozen stage-1 policy (no training), seeds 0-4,
# 100 episodes per context on the evaluation layouts (env seeds 5000-5099).
#   D1         = context shield, 7 cm keep-out zone in context 2
#   D1+escape  = the same shield + deadlock escape
#   E1 / E2    = steering (64 policy samples, Q - 1000 x rule cost, horizon 5); E2 doubles the policy std
# Needs checkpoints/stage100/s1_s<seed> (shipped for seed 0; seeds 1-4 come from 2_train_study2.sh).
# Context 1 of D1 / D1+escape comes from 4_analyze.sh (its zone is the same as in study 2).
# About 1-2 h in total. Output: logs/tall7/ (D1), results/steer/ (E1, E2).
#
# Usage: bash 3_eval_study3.sh            # seeds 0-4
#        bash 3_eval_study3.sh 0          # only seed 0 (works with the shipped checkpoint)
set -e
cd "$(dirname "$0")"
SEEDS=${*:-0 1 2 3 4}
mkdir -p logs/tall7 logs/steer results/steer
for k in $SEEDS; do
  ck=checkpoints/stage100/s1_s$k
  echo "== seed $k: D1 / D1+escape (context 2, 7 cm zone)"
  python diagnose_shield.py $ck --episodes 100 --contexts 2 --modes shield escape --tall_radius 0.07 \
      > logs/tall7/s1_s$k.log 2>&1
  grep "^c=2" logs/tall7/s1_s$k.log
  echo "== seed $k: E1 steering"
  rm -f results/steer/e_s$k.csv
  python steer_eval.py $ck --episodes 100 --out results/steer/e_s$k.csv > logs/steer/e_s$k.log 2>&1
  tail -3 logs/steer/e_s$k.log
  echo "== seed $k: E2 steering, policy std x 2"
  rm -f results/steer/eplus_s$k.csv
  python steer_eval.py $ck --episodes 100 --std_scale 2 --out results/steer/eplus_s$k.csv > logs/steer/eplus_s$k.log 2>&1
  tail -3 logs/steer/eplus_s$k.log
done
