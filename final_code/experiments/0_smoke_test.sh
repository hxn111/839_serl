#!/usr/bin/env bash
# Quick check that the installation works (about 5 minutes with a GPU).
# Uses the shipped seed-0 checkpoints and results, and trains one tiny run.
# Everything it writes goes to results_smoke/, logs/smoke/ and checkpoints/smoke/,
# which can be deleted afterwards.
set -e
cd "$(dirname "$0")"
export MUJOCO_GL=${MUJOCO_GL:-egl}
mkdir -p results_smoke

echo "== 1/5 scripted expert (2 episodes per path, no window)"
python scripted_demo.py --env PandaPickPlaceCupContext-v0 --mode mixed --successes 2 --seed 1000 \
    --record results_smoke/demo_check.pkl --noise 0.01

echo "== 2/5 training: condition c2 for 3000 env steps (learner + actor, no W&B)"
python sweep.py --name smoke --conds c2 --seeds 0 --env_steps 3000 --jobs 1 --debug
ls checkpoints/smoke/c2_s0

echo "== 3/5 study 3 layers on the shipped stage-1 policy (2 episodes per context)"
python diagnose_shield.py checkpoints/stage100/s1_s0 --episodes 2 --modes shield escape --tall_radius 0.07
python steer_eval.py checkpoints/stage100/s1_s0 --episodes 2

echo "== 4/5 figures from the shipped results"
python make_figures.py --out results_smoke/figures
python make_diagrams.py --out results_smoke/figures
python make_sim_figures.py plot --out results_smoke/figures

echo "== 5/5 one video"
python make_videos.py --only FC2 --out results_smoke/videos

echo
echo "SMOKE TEST PASSED. Outputs in results_smoke/, logs/smoke/ and checkpoints/smoke/ (safe to delete)."
