#!/usr/bin/env bash
# Launch one condition of the cup study.
#
#   bash run.sh <condition> learner [extra flags]   # in one terminal
#   bash run.sh <condition> actor   [extra flags]   # in another terminal
#   bash run.sh <condition> both    [extra flags]   # both in one terminal (logs to logs/)
#
# Conditions:
#   a1  penalty only                 random cup, no context
#   b1  shield (cup only)            random cup, no context
#   c0  intervention (cup only)      random cup, no context
#   a2  penalty + preference reward  context c (1 over / 2 around)
#   b2  context shield               context c
#   c1  context intervention         context c (simulated human with preference)
#   c2  c1 + takeover penalty        the overridden policy action is stored as a
#                                    terminal transition with reward -1
#
# Two-stage study (the preference appears after the task is learned):
#   s1    stage 1: context in the observation, cup-hit penalty only, no layer
#   s2b   stage 2, preference written into the reward (a2's reward)
#   s2c   stage 2, simulated human + takeover penalty (c2's setup)
#   s2c1  stage 2, simulated human, no penalty (c1's setup; ablation)
#   s2s   stage 2, context shield (b2's setup; deck name FB1)
# Stage 2 needs --init_checkpoint <stage-1 checkpoint dir> (same seed), e.g.
#   bash run.sh s2c learner --init_checkpoint checkpoints/stage/s1_s0 --seed 0
#   bash run.sh s2c actor   --init_checkpoint checkpoints/stage/s1_s0 --seed 0
# It saves a checkpoint every 5k updates and takes no random actions.
#
# Extra flags go last and override the defaults, e.g. --seed 1, --debug,
# --safety_penalty -0.1, --intervention_delay 5. Use the same --seed for the
# learner and actor. Each condition has its own port, so different conditions
# can run at the same time; to run the same condition twice at once (two
# seeds), also pass a different --port to that pair, e.g. --port 5600.
set -e
cd "$(dirname "$0")"

COND=${1:?usage: run.sh <a1|b1|c0|a2|b2|c1|c2|s1|s2b|s2c|s2c1|s2s> <learner|actor|both> [flags]}
ROLE=${2:?usage: run.sh <condition> <learner|actor|both> [flags]}
shift 2

EXTRA=()
RANDOM_STEPS=1000
CKPT_PERIOD=20000
case "$COND" in
  a1) ENV=PandaPickPlaceCupRandCup-v0;     SAFETY=none;         DEMOS=mixed_randcup_40_demos.pkl;    PORT=5510 ;;
  b1) ENV=PandaPickPlaceCupRandCup-v0;     SAFETY=shield;       DEMOS=mixed_randcup_40_demos.pkl;    PORT=5520 ;;
  c0) ENV=PandaPickPlaceCupRandCup-v0;     SAFETY=intervention; DEMOS=mixed_randcup_40_demos.pkl;    PORT=5530 ;;
  a2) ENV=PandaPickPlaceCupContextPref-v0; SAFETY=none;         DEMOS=mixed_ctx_pref_40_demos.pkl;       PORT=5540 ;;
  b2) ENV=PandaPickPlaceCupContext-v0;     SAFETY=shield;       DEMOS=mixed_ctx_40_demos.pkl;            PORT=5550 ;;
  c1) ENV=PandaPickPlaceCupContext-v0;     SAFETY=intervention; DEMOS=mixed_ctx_40_demos.pkl;            PORT=5560 ;;
  c2) ENV=PandaPickPlaceCupContext-v0;     SAFETY=intervention; DEMOS=mixed_ctx_40_demos.pkl;            PORT=5570
      EXTRA=(--takeover_penalty -1) ;;
  s1)   ENV=PandaPickPlaceCupContext-v0;     SAFETY=none;         DEMOS=mixed_ctx_40_demos.pkl;      PORT=5610 ;;
  s2b)  ENV=PandaPickPlaceCupContextPref-v0; SAFETY=none;         DEMOS=mixed_ctx_pref_40_demos.pkl; PORT=5620 ;;
  s2c)  ENV=PandaPickPlaceCupContext-v0;     SAFETY=intervention; DEMOS=mixed_ctx_40_demos.pkl;      PORT=5630
        EXTRA=(--takeover_penalty -1) ;;
  s2c1) ENV=PandaPickPlaceCupContext-v0;     SAFETY=intervention; DEMOS=mixed_ctx_40_demos.pkl;      PORT=5640 ;;
  s2s)  ENV=PandaPickPlaceCupContext-v0;     SAFETY=shield;       DEMOS=mixed_ctx_40_demos.pkl;      PORT=5650 ;;
  *) echo "unknown condition: $COND"; exit 1 ;;
esac
if [[ "$COND" == s2* ]]; then
  [[ " $* " == *" --init_checkpoint "* ]] || { echo "$COND needs --init_checkpoint <stage-1 checkpoint dir>"; exit 1; }
  RANDOM_STEPS=0
  CKPT_PERIOD=5000
fi

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.05

STAMP=$(date +%Y%m%d_%H%M%S)
COMMON=(--env "$ENV" --safety "$SAFETY" --exp_name "$COND" --seed 0 --port "$PORT" --training_starts 1000 "${EXTRA[@]}")

learner() {
  python async_sac_state_sim.py --learner "${COMMON[@]}" \
    --critic_actor_ratio 8 --batch_size 256 \
    --demo_path "$(pwd)/$DEMOS" \
    --checkpoint_period "$CKPT_PERIOD" --checkpoint_path "$(pwd)/checkpoints/${COND}_${STAMP}" \
    "$@"
}
actor() {
  python async_sac_state_sim.py --actor "${COMMON[@]}" --random_steps "$RANDOM_STEPS" "$@"
}

case "$ROLE" in
  learner) learner "$@" ;;
  actor) actor "$@" ;;
  both)
    mkdir -p logs
    LOG="logs/${COND}_${STAMP}"
    echo "condition $COND: logs in $LOG.{learner,actor}.log, checkpoints in checkpoints/${COND}_${STAMP}"
    learner "$@" > "$LOG.learner.log" 2>&1 &
    LPID=$!
    trap 'kill $LPID $APID 2>/dev/null; wait' INT TERM EXIT
    sleep 10
    actor "$@" > "$LOG.actor.log" 2>&1 &
    APID=$!
    echo "running (learner pid $LPID, actor pid $APID). Ctrl+C stops both."
    wait $APID
    ;;
  *) echo "role must be learner, actor or both"; exit 1 ;;
esac
