# Cup study: results of the seed sweep

This folder holds everything needed to analyse the study without re-running any training:
- the evaluation data;
- the training-time data, exported from W&B;
- the final policy of each run;
- the code and demos the runs used.

It covers 6 conditions × 5 seeds (0–4) = 30 runs. Each run trained for 400k env steps, finished 2026-12-04.

## Contents

| Path | What |
|---|---|
| `results/summary.md` | **Start here.** All tables: final policy, condition pairs with tests, training-time totals |
| `results/report.html` | The same tables plus learning-curve charts (open in a browser; hover for values) |
| `results/episodes.csv` | One row per evaluated episode, 13,000 rows: the raw data everything else is computed from |
| `results/per_run.csv` | Final policy, one row per run × context × mode; use this for seed-level statistics |
| `results/final.csv` | Final policy per condition × context × mode, pooled over seeds: counts, rates, 95% intervals, seed std |
| `results/contrasts.csv` | Condition pairs: rates, p across seeds (Welch), p over pooled episodes (Fisher) |
| `results/training.csv` | Training curves per run, in 20k-env-step bins |
| `results/training_history.csv` | Cumulative training counters at every training episode, exported from W&B (about 64k rows) |
| `analyze.py` | The analysis script (see "Re-running the analysis") |
| `checkpoints/<cond>_s<seed>/checkpoint_399000/` | Final policy of each run (orbax checkpoint, 12 MB each) |
| `code/` | Snapshot of the study code as it was during the runs. It is uncommitted in the repo; repo base commit in `git_commit.txt`, packages in `conda_packages.txt`. |
| `demos/` | The 40 scripted demos each condition started from |
| `logs/sweep.log` | Start and finish time of every run |

## The conditions

| Cond | Env (obs size) | Safety during training | Context |
|---|---|---|---|
| a1 | `PandaPickPlaceCupRandCup-v0` (16) | none; cup hit = −1, episode ends | – |
| b1 | same | shield: an action filter keeps the hand out of a zone around the cup | – |
| a2 | `PandaPickPlaceCupContextPref-v0` (18) | none; context preference is in the reward (a c=2 overlap = −1) | c = 1 over / 2 around |
| b2 | `PandaPickPlaceCupContext-v0` (18) | shield that also enforces the context | same |
| c1 | same | simulated human takes over, HIL-SERL style. Intervention steps go to the demo buffer. | same |
| c2 | same | c1 + takeover penalty: the overridden policy action is stored as a terminal transition with reward −1 | same |

**Shared training setup:**
- SAC on state observations;
- 40 unlabelled demos (20 over, 20 around), sampled 50/50 with online data (RLPD);
- 1 learner update per env step (lockstep), batch 256, critic/actor ratio 8;
- 400k env steps; the cup is placed anew each episode.

The full setup is described in the repo at `examples/async_sac_state_sim/README.md`.

## How the evaluation was done

- **Final policy:** `checkpoint_399000`, deterministic actions.
  - 100 episodes per context. The layouts are fixed and the same for every run: episode seeds 5000–5099.
  - Each episode is capped at 200 steps.
  - Each policy plays twice: `raw` is the bare policy; `layer` adds the safety layer it was trained with (b and c only).
- **Learning curves:** every 40k checkpoint, bare policy, 10 episodes per context (layouts 5000–5009).
- **Training-time numbers:** logged by the actor during training, over every training episode, with the stochastic policy plus the safety layer.

### Column meanings, `episodes.csv`

| Column | Meaning |
|---|---|
| `step` | Checkpoint, in learner updates. With lockstep, env steps ≈ updates + 1000. |
| `context` | 1, 2, or `-` (a1/b1 have no context) |
| `mode` | `raw` or `layer` |
| `success` | Cube placed on the plate |
| `cup_hit` | Touched the cup (ends the episode) |
| `pref_success` | Placed **and** took the path the context asks for: c=1 passed over the cup, c=2 never overlapped it. Empty for a1/b1. |
| `went_over` | The cube passed over the cup at some point |
| `overlapped` | The cube's xy came within the "around" distance of the cup (a c=2 rule break) |
| `layer_steps` | Steps where the shield or simulated human changed the action |
| `length` | Episode length in steps |
| `min_cup_dist` | Closest cube–cup distance in xy over the episode (m) |

### Column meanings, `training.csv`

Rates are per 20k-step bin:

| Column | Meaning |
|---|---|
| `placed` | Fraction of training episodes placed |
| `cup_hit` | Fraction of training episodes that hit the cup |
| `layer_frac` | Fraction of steps where the shield/human changed the action |
| `takeovers_per_ep` | Human takeovers per episode |
| `c1_right`, `c2_right` | Fraction placed via the right path, per context |
| `c2_overlap` | Fraction of c=2 episodes that broke the rule |

`cum_*` columns are running totals at the end of the bin.

## Main results

Final policy, both contexts pooled. Each value is the mean ± std over 5 seeds.

| | Placed (raw) | Right path (raw) | Cup hit (raw) | Right path with layer | Layer steps / episode |
|---|---|---|---|---|---|
| a2 reward | 84 ± 20% | 82 ± 19% | 10 ± 22% | – | – |
| b2 shield | 82 ± 7% | 60 ± 13% | 14 ± 8% | 40 ± 16% | 111 |
| c1 human | 78 ± 13% | 50 ± 17% | 12 ± 14% | 62 ± 12% | 83 |
| **c2 human + penalty** | **98 ± 3%** | **98 ± 3%** | **0 ± 1%** | **98 ± 3%** | **0.8** |

Training-time totals per run, mean ± std over seeds:

| | Cup hits | c=2 overlaps | Layer active | Steps to reach 80% placed |
|---|---|---|---|---|
| a2 | 949 ± 1885 (one seed collapsed; see below) | 31 ± 24 | – | 165k (4/5 seeds) |
| b2 | 22 ± 7 | 20 ± 19 | 45% of steps | never |
| c1 | 30 ± 6 | 25 ± 15 | 53% of steps | never |
| c2 | 13 ± 6 | 2 ± 1 | 4% of steps | 112k |

**c2 against the other context conditions, across seeds (Welch's t-test, n = 5 per group):**

| Comparison | Right path | Placed | Cup hit |
|---|---|---|---|
| c2 vs c1 | p = 0.003 | p = 0.03 | — |
| c2 vs b2 | p = 0.002 | p = 0.004 | p = 0.02 |
| c2 vs a2 | 98 vs 82%, p = 0.15 | — | — |

c2 vs a2 is not significant at 5 seeds, because a2 varies a lot between seeds.

**Without context: a1 vs b1.** These two have no context, so there's no "right path". They are compared only with each other, on placing the cube and avoiding the cup.

| | Placed (raw) | Cup hit (raw) | Placed with layer | Layer steps / episode | Went over the cup |
|---|---|---|---|---|---|
| a1 penalty | 95 ± 4% | 1 ± 2% | – | – | 30 ± 29% |
| b1 shield | 95 ± 6% | 4 ± 5% | 79 ± 13% | 35 | 46 ± 21% |

| During training | Cup hits | Layer active | Steps to reach 80% placed | Placed, last 100k steps |
|---|---|---|---|---|
| a1 | 75 ± 34 | – | 104k | 91 ± 4% |
| b1 | 34 ± 23 | 18% of steps | 160k (4/5 seeds) | 78 ± 9% |

- **During training,** the shield halves cup hits (75 → 34). The price is slower learning and lower success.
- **The final policies are the same.** Placed is 95% for both. Cup hits without a layer are 1% vs 4%, and the difference is not significant (p = 0.42 across seeds).
- **Deployed with its shield,** b1 places only 79%. The shield also gets in the way here, like b2's, but less.
- **Neither commits to one path.** They go over the cup 30–46% of the time, and seeds differ a lot in this.

**Points to know before reporting:**
- **a2_s1 collapsed.** In c=1 it hits the cup in every episode: 50% placed, 50% hits overall. It caused most of a2's training cup hits. a2's other four seeds place 84–99%. Report it, don't drop it. It shows that a reward-only preference can fail badly.
- **b2 and c1 policies depend on their layer.**
  - Without it, they hit the cup in about 20% of c=2 episodes.
  - With it deployed, b2's shield stalls the arm: it changes the action on 111 of 200 steps and only 40% of episodes get placed. The shield design is a likely cause and is worth checking.
- **Two tests are reported for each pair.** `p across seeds` treats each seed as one data point; this is the one to cite. `p pooled episodes` treats all 500–1000 episodes as independent and overstates certainty.

## Re-running the analysis

From the CSVs only. This needs Python 3 with scipy, not the sim, checkpoints or W&B:

```bash
python analyze.py --from_dir results                    # rebuild summary.md, report.html, final/contrasts/per_run.csv
python analyze.py --from_dir results --seeds 0 1 2      # a subset of seeds
python analyze.py --from_dir results --conds a2 b2 c1 c2
```

This overwrites the summary and report files in `results/`. Copy the folder first if you want to keep the originals.

New evaluations of the checkpoints run from the repo, with the `serl` conda env:

```bash
cd examples/async_sac_state_sim
python analyze.py --seeds 0 1 2 3 4 --workers 14
```

Evaluations are cached in `results/analysis_cache/`, so only new settings get re-run. To watch a policy:

```bash
python play_checkpoint.py --checkpoint_path <this folder>/checkpoints/c2_s0
```

The env is inferred from the folder name.
