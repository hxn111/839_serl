# Safe RL with a context preference: penalty, shield, intervention and steering

This folder contains all the code and data needed to reproduce the results of our final report.

**The task.** A simulated Franka Panda arm (MuJoCo) picks up a cube and places it on a plate. A cup stands between them.
- Touching the cup is a safety violation: reward −1 and the episode ends.
- In the context tasks, a context `c` (given to the policy in its observation) says how the cube must pass the cup:
  - `c = 1`: carry it **over** the cup.
  - `c = 2`: carry it **around** the cup.

**What we compare.** Ways to make the robot safe and to teach it this preference:
- reward/penalty
- a shield (an action filter)
- a simulated human who takes over (intervention), with or without a penalty for the takeover
- inference-time steering

The RL algorithm is SAC with RLPD-style demo sampling. It is built on the [SERL](https://github.com/rail-berkeley/serl) code base, which is included here with our changes.

---

## 0. TL;DR: the exact commands

```bash
# one-time setup (section 2)
conda create -n serl python=3.10 -y
conda activate serl
cd final_code
pip install -r environment/requirements-serl-frozen.txt
pip install -r environment/requirements-plot.txt
pip install --no-deps -e franka_sim -e serl_launcher
wandb login                                   # optional, see section 2.4

# every time
conda activate serl
cd final_code/experiments

bash 0_smoke_test.sh          # ~5 min:  checks that everything runs
bash 5_figures_and_videos.sh  # ~30 min: all figures and videos, from the shipped results and checkpoints

# full reproduction from scratch (section 4)
bash 1_train_study1.sh        # ~14 h on one GPU
bash 2_train_study2.sh        # ~4 h on one GPU
bash 3_eval_study3.sh         # ~1-2 h
bash 4_analyze.sh             # ~1-2 h
bash 5_figures_and_videos.sh  # ~30 min
```

**All commands are run from `final_code/experiments/`, with the `serl` conda environment active.** The scripts call plain `python`, so the right environment must be active.

---

## 1. What is in this folder

```
final_code/
├── README.md                         this file
├── LICENSE.serl                      license of the original SERL code (MIT)
├── environment/
│   ├── requirements-serl-frozen.txt  exact package versions we used (pip freeze)
│   └── requirements-plot.txt         matplotlib + pandas, for the figures
├── franka_sim/                       MuJoCo simulation (Python package, modified from SERL)
│   └── franka_sim/envs/
│       ├── panda_pick_place_cup_gym_env.py   the task: scene, reward, context rule
│       ├── safety_wrappers.py                shields, deadlock escape, simulated human
│       └── xmls/arena_pick_place_cup.xml     the scene (table, cube, cup, plate)
├── serl_launcher/                    SAC agent, replay buffers, training utilities (modified from SERL)
└── experiments/                      everything you run lives here
    ├── 0_smoke_test.sh ... 5_figures_and_videos.sh   the reproduction steps (section 4)
    ├── async_sac_state_sim.py        training: learner + actor, safety layers, logging
    ├── run.sh                        launches one learner / actor pair for one condition
    ├── sweep.py                      runs many conditions x seeds, a few at a time
    ├── analyze.py                    evaluates trained policies -> tables, CSVs, HTML report
    ├── diagnose_shield.py            Study 3: D1 shield / D1 + escape on the stage-1 policy
    ├── steer_eval.py                 Study 3: E1 / E2 steering on the stage-1 policy
    ├── make_figures.py               charts of the report (from results/)
    ├── make_sim_figures.py           scene renders and cube-trajectory figures
    ├── make_diagrams.py              concept diagrams
    ├── make_videos.py                one video per condition
    ├── play_checkpoint.py            watch a policy live in a MuJoCo window
    ├── scripted_demo.py              scripted expert: makes the demonstration files
    ├── mixed_randcup_40_demos.pkl    demos for the no-context conditions (a1, b1)
    ├── mixed_ctx_40_demos.pkl        demos for the context conditions (b2, c1, c2, s1, s2s, s2c1, s2c)
    ├── mixed_ctx_pref_40_demos.pkl   the same demos with the preference reward (a2, s2b)
    ├── checkpoints/                  SHIPPED: final policies of seed 0 (see 1.2)
    ├── results/                      SHIPPED: our evaluation results (see 1.3)
    └── logs/tall7/                   SHIPPED: our Study 3 D1 logs (context 2)
```

### 1.1 Condition names: report ↔ code

The report uses one set of names and the code uses another. In the code, the condition is the `<cond>` argument of `run.sh` / `sweep.py` and the prefix of every checkpoint folder.

| Study | Report name | Code | What it is |
|---|---|---|---|
| 0 | A0 | `a1` | Cup penalty only, no context |
| 0 | B0 | `b1` | Shield around the cup during training, no context |
| 1 | A1 | `a2` | Preference written into the reward |
| 1 | B1 | `b2` | Context shield during training |
| 1 | C1 | `c1` | Simulated human intervention during training |
| 1 | C2 | `c2` | C1 + takeover penalty (the overridden action is stored with reward −1) |
| 2 | Stage-1 policy | `s1` | 200k steps, context in the observation, cup penalty only |
| 2 | FA1 | `s2b` | s1 fine-tuned 100k steps with the preference reward |
| 2 | FB1 | `s2s` | s1 fine-tuned 100k steps with the context shield |
| 2 | FC1 | `s2c1` | s1 fine-tuned 100k steps with intervention |
| 2 | FC2 | `s2c` | s1 fine-tuned 100k steps with intervention + takeover penalty |
| 3 | D1 | `s1` + shield | Frozen s1 policy + context shield (7 cm zone), no training |
| 3 | D1 + escape | `s1` + escape | D1 + deadlock escape |
| 3 | E1 | `s1` + steering | Frozen s1 + value-based steering (64 policy samples) |
| 3 | E2 | `s1` + steering | E1 with the policy's sampling std doubled |

Studies 0 and 1 train from scratch for 400k environment steps. Every condition uses 5 seeds (0–4).

### 1.2 Shipped checkpoints (seed 0 only, 128 MB)

The final policy of **seed 0** of every trained condition is included, so you can watch policies, run Study 3 and make the videos without training:

```
experiments/checkpoints/sweep/{a1,a2,b1,b2,c1,c2}_s0/checkpoint_399000
experiments/checkpoints/stage100/s1_s0/checkpoint_199000
experiments/checkpoints/stage100/{s2b,s2s,s2c1,s2c}_s0/checkpoint_99000
```

- Seeds 1–4 are not included because of their size (about 0.5 GB). They are recreated by steps 1 and 2 of section 4.
- Each folder also has a `DONE` file, so `sweep.py` treats seed 0 as finished and does not retrain it. To retrain seed 0, delete that folder first.

### 1.3 Shipped results

These are the outputs of our full runs (5 seeds). They are exactly what the report's numbers and figures were made from.

| Path | What | Made by |
|---|---|---|
| `results/analysis_s01234/` | Studies 0 + 1: `summary.md` (all tables), `report.html` (open in a browser), CSVs | `4_analyze.sh` |
| `results/stage100_analysis_s01234/` | Studies 2 + 3 (incl. D1 / D1 + escape in context 1) | `4_analyze.sh` |
| `logs/tall7/s1_s<k>.log` | Study 3, D1 / D1 + escape in context 2 (7 cm zone) | `3_eval_study3.sh` |
| `results/steer/e_s<k>.csv`, `eplus_s<k>.csv` | Study 3, E1 / E2 per episode | `3_eval_study3.sh` |
| `results/figdata/` | Simulated cube paths for the trajectory figure | `make_sim_figures.py sim` |

---

## 2. Installation

### 2.1 What you need

| | Tested with | Minimum |
|---|---|---|
| OS | Ubuntu Linux (kernel 7.0), x86-64 | Linux. macOS / Windows were not tested |
| Python | 3.10 (conda) | 3.10. JAX / TF versions below need 3.10 or newer |
| GPU | NVIDIA RTX 5090, 32 GB, driver 580 | Any NVIDIA GPU with a CUDA-12 driver; each run uses ≤ 1.6 GB of GPU memory |
| CPU / RAM | 20 cores, 32 GB | 8 cores, 16 GB (fewer parallel runs) |
| Disk | | ~10 GB for the environment, ~15 GB for all training checkpoints |

- **Without a GPU** everything still runs on the CPU. Training is about 25× slower, so the full reproduction would take several days; figures, videos and Study 3 are still fine.
- **Conda:** install Miniconda or Anaconda first if you do not have it.

### 2.2 Create the environment

Run these commands from the folder that contains `final_code/`:

```bash
conda create -n serl python=3.10 -y
conda activate serl
cd final_code

# 1. exact versions we used (JAX 0.6.1 with CUDA 12, Flax, TensorFlow, MuJoCo 2.3.7, gym 0.26, ...)
pip install -r environment/requirements-serl-frozen.txt

# 2. plotting (figures only)
pip install -r environment/requirements-plot.txt

# 3. the two packages of this folder, editable, without touching the versions above
pip install --no-deps -e franka_sim -e serl_launcher
```

Notes on these steps:
- Step 1 also installs `agentlace` from GitHub (a pinned commit), so it needs `git` and internet access.
- If step 1 fails on a package that your system cannot build, install the remaining ones and then retry; the key versions are `jax==0.6.1`, `jaxlib==0.6.1`, `jax-cuda12-plugin==0.6.1`, `flax==0.10.7`, `mujoco==2.3.7`, `gym==0.26.2`, `numpy==2.2.6`.
- **CPU-only machine:** step 1 also works there; JAX prints a warning that no GPU is found and falls back to the CPU.

### 2.3 Check the installation

```bash
python -c "import jax, franka_sim, serl_launcher; print(jax.devices())"
```

- With a GPU this prints `[CudaDevice(id=0)]`; without one, `[CpuDevice(id=0)]`.
- Warnings like "Gym has been unmaintained since 2022 ..." are expected and harmless.

### 2.4 Weights & Biases (optional, but needed for some tables)

Training logs its curves to [W&B](https://wandb.ai) (project `serl_dev`, under your default W&B entity). `analyze.py` reads them back for the training-time results: cup hits, rule violations and takeovers *during* training, and the training curves in Studies 0 and 2.

- **With W&B:** create a free account and run `wandb login` once.
- **Without W&B:** pass `--debug` to the training scripts (e.g. `bash 1_train_study1.sh --debug`) and `--no_wandb` to `4_analyze.sh`.
  - Training and the final-policy evaluation work the same.
  - Only the training-time tables and curves are left out.
  - The shipped `results/` folders still contain our training-time data, so the figures can still be made.
- **Do not** start training without either `wandb login` or `--debug`: W&B then waits for an interactive login and the run hangs.

### 2.5 Headless machines (no display)

- Videos and renders use MuJoCo's offscreen EGL renderer. The scripts set `MUJOCO_GL=egl` themselves.
- If EGL is not available (e.g. no NVIDIA driver), use `export MUJOCO_GL=osmesa` (needs `libosmesa6`).
- `play_checkpoint.py` and `scripted_demo.py --view` open a window and need a display.

---

## 3. Quick start (no training needed)

All from `final_code/experiments/` with `conda activate serl`.

### 3.1 Smoke test (~5 minutes)

```bash
bash 0_smoke_test.sh
```

It runs each part once, briefly:
1. the scripted expert;
2. a 3000-step training run (learner + actor);
3. the Study 3 layers on the shipped stage-1 policy;
4. the figures from the shipped results;
5. one video.

- **Success:** it ends with `SMOKE TEST PASSED`.
- **Cleanup:** delete `results_smoke/`, `logs/smoke/` and `checkpoints/smoke/` afterwards.

### 3.2 All figures and videos of the report (~30 minutes)

```bash
bash 5_figures_and_videos.sh
```

The output goes to `experiments/figures/` and `experiments/videos/`. The table in section 5 says which file is which figure.

### 3.3 Watch a policy (needs a display)

```bash
# FC2 policy (seed 0), context 2
python play_checkpoint.py --checkpoint_path checkpoints/stage100/s2c_s0 --env PandaPickPlaceCupContext-v0 --context 2 --seed 5000

# D1 + escape: the stage-1 policy with the shield + deadlock escape
python play_checkpoint.py --checkpoint_path checkpoints/stage100/s1_s0 --safety escape --context 2 --seed 5000
```

- **Context keys:** in the viewer, press `1` / `2` to switch the context (it takes effect immediately).
- **Safety layer:** `--safety none|shield|escape|intervention` selects the layer.
- **Layouts:** `--seed 5000` starts at the evaluation layouts.
- **Output:** the terminal prints the outcome of each episode.

---

## 4. Full reproduction from scratch

Run the steps in order. Each script is short and commented, so open it to see the exact command.

- **Stopping and resuming:** steps 1 and 2 can be stopped with Ctrl+C and restarted. Finished runs (those with a `DONE` file) are skipped, and unfinished ones restart from scratch.
- **Progress:** `python sweep.py --name sweep --status` (or `--name stage100`) shows done / % / waiting for each run. Logs go to `logs/<sweep name>/`.

### Step 1: Studies 0 and 1, train from scratch (`1_train_study1.sh`)

```bash
bash 1_train_study1.sh            # add --debug if you do not use W&B
```

- **Runs:** 6 conditions (`a1 a2 b1 b2 c1 c2`) × 5 seeds × 400k environment steps, 4 runs at a time.
- **Time:** 13.5 h for us on one RTX 5090.
- **Output:** `checkpoints/sweep/<cond>_s<seed>/`.
- **Seed 0 is already shipped** and is skipped. Delete `checkpoints/sweep/` first to retrain it too.

### Step 2: Study 2, stage 1 and fine-tuning (`2_train_study2.sh`)

```bash
bash 2_train_study2.sh            # add --debug if you do not use W&B
```

- **Runs:**
  - `s1` (stage 1): 200k steps per seed.
  - `s2b`, `s2s`, `s2c1`, `s2c`: 100k steps each, starting from the final `s1` checkpoint of the same seed. Each one starts automatically as soon as its `s1` run is done.
- **Output:** `checkpoints/stage100/<cond>_s<seed>/`.
- **Time:** about 4 h in total on one GPU.
- **Seed 0 is shipped** and is skipped.
- **Note:** in our own runs, `s1` for seeds 0 and 1 was trained by an earlier sweep with the same settings. All other runs were made exactly by this script.

### Step 3: Study 3, deployment-time layers (`3_eval_study3.sh`)

```bash
bash 3_eval_study3.sh             # seeds 0-4 (needs step 2)
bash 3_eval_study3.sh 0           # seed 0 only: works right away with the shipped checkpoint
```

- **What it runs:** the frozen `s1` policy of each seed under D1 / D1 + escape (context 2, 7 cm zone) and E1 / E2 (both contexts), 100 episodes per context.
- **Output:** `logs/tall7/`, `logs/steer/`, `results/steer/`. **It overwrites the shipped files of the seeds it runs.**
- **Where context 1 comes from:** D1 and D1 + escape in context 1 come from step 4, because their zone in context 1 is the same as in Study 2.

### Step 4: Evaluation and tables (`4_analyze.sh`)

```bash
bash 4_analyze.sh                 # add --no_wandb if you trained with --debug
```

- **What it evaluates:** the final policy of every run, 100 episodes per context on fixed layouts (environment seeds 5000–5099, the same for every run). Each policy is played alone and, where it applies, with its safety layer.
- **What else it writes:**
  - learning curves from the saved checkpoints;
  - the training-time counters from W&B;
  - statistical tests (Fisher's exact test over episodes, Welch's t-test over seeds).
- **Output:** `results/analysis_s01234/` and `results/stage100_analysis_s01234/` (overwrites the shipped ones). Start with `summary.md` and `report.html`.
- **Rebuilding tables only:** to rebuild the tables and the HTML report from the existing CSVs, without any checkpoints (a few seconds):
  ```bash
  python analyze.py --from_dir results/analysis_s01234
  python analyze.py --from_dir results/stage100_analysis_s01234 --sweep stage100
  ```

### Step 5: Figures and videos (`5_figures_and_videos.sh`)

```bash
bash 5_figures_and_videos.sh
```

- **Figures:** made from whatever is in `results/` and `logs/`: your outputs of steps 3–4, or the shipped ones.
- **Videos:** use the seed-0 checkpoints.

---

## 5. Where each result of the report comes from

| Report item | File (after step 5) | Data |
|---|---|---|
| Task figure (two ways past the cup), title render | `figures/task_topdown.png`, `figures/scene_front.png` | simulation |
| Study 0: safety while learning | `figures/s0_training_hits_placed.png` | `results/analysis_s01234/` (W&B part) |
| Study 1: takeovers; the layer vs the policy alone | `figures/s1_takeovers.png`, `figures/s1_layer_vs_alone.png` | `results/analysis_s01234/` |
| Study 1 table | `results/analysis_s01234/summary.md` | same |
| Study 2: fine-tune curves; violations and takeovers | `figures/s2_finetune_curves.png`, `figures/s2_violations_takeovers.png` | `results/stage100_analysis_s01234/` |
| Study 2 table (incl. p-values) | `results/stage100_analysis_s01234/summary.md` | same |
| Study 3: outcomes (D1, D1 + escape, E1, E2 vs FC2) | `figures/s3_outcomes.png`, table `figures/s3_summary.csv` | `logs/tall7/`, `results/steer/`, `results/stage100_analysis_s01234/` |
| Study 3: cube paths in context 2 | `figures/s3_traj_c2_with_steering.png` | `results/figdata/` |
| Concept diagrams | `figures/diagram_*.png` | none |
| Videos, one per condition | `videos/study<k>_<name>.mp4`, plain per-context copies in `videos/plain/` | seed-0 checkpoints |

**Evaluation protocol** (all studies):
- Policies are played deterministically (the mean action).
- 100 episodes per context, on environment seeds 5000–5099 (cube, cup and plate positions).
- Results are reported as mean ± std over the 5 training seeds.
- A trained condition is evaluated **without** its training-time layer ("policy alone") unless stated otherwise.

---

## 6. Running things by hand

The step scripts are thin wrappers. The underlying tools are:

```bash
# one condition, learner + actor in one terminal (logs in logs/); Ctrl+C stops both
bash run.sh c2 both --seed 0 --debug
# or in two terminals (same --seed in both):
bash run.sh c2 learner --seed 0
bash run.sh c2 actor   --seed 0
# a fine-tune needs the stage-1 checkpoint folder:
bash run.sh s2c both --init_checkpoint checkpoints/stage100/s1_s0 --seed 0

# re-make the demonstration files (scripted expert, 20 over + 20 around)
python scripted_demo.py --env PandaPickPlaceCupRandCup-v0 --mode mixed \
    --record mixed_randcup_40_demos.pkl --successes 20 --noise 0.01 --seed 1000
python scripted_demo.py --env PandaPickPlaceCupContext-v0 --mode mixed \
    --record mixed_ctx_40_demos.pkl --pref_record mixed_ctx_pref_40_demos.pkl \
    --successes 20 --noise 0.01 --seed 1000

# Study 3 on one checkpoint, fewer episodes
python diagnose_shield.py checkpoints/stage100/s1_s0 --episodes 10 --modes raw shield escape --tall_radius 0.07
python steer_eval.py checkpoints/stage100/s1_s0 --episodes 10 [--std_scale 2]

# videos of some conditions only (names: A0 B0 A1 B1 C1 C2 S1 FA1 FB1 FC1 FC2 D1 D1esc E1 E2)
python make_videos.py --only FC2 D1esc
python make_videos.py --only A1 --plain --out videos/plain
```

- **Ports:** `run.sh` gives each condition its own network port, so different conditions can run at the same time. To run the same condition twice at once, give the second pair `--port <other>`.
- **Lockstep:** `sweep.py` runs in lockstep (`--lockstep_utd 1`): exactly one learner update per environment step, independent of machine load. A manual `run.sh` run does not, so its update ratio depends on speed.

**Main training settings:**

| Setting | Value |
|---|---|
| Algorithm | SAC, 10 critics (REDQ, min over 2) |
| Discount | 0.99 |
| Batch | 256, half from the demo buffer (RLPD) |
| Updates per env step | 1 (lockstep) |
| Critic : actor update ratio | 8 |
| Demos | 40 scripted |
| Episode length | 200 steps (50 Hz) |

**Main safety settings:**
- **Training shield:** 11 cm keep-out zone.
- **Study 3 shield:** 7 cm keep-out zone in context 2.
- **Takeover penalty:** −1, stored as one extra terminal transition per takeover.
- **Steering:** 64 samples, λ = 1000, horizon 5.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `No module named gym` / `jax` from `run.sh` or `sweep.py` | The `serl` environment is not active: `conda activate serl`. The scripts call plain `python`. |
| A training run hangs right at the start | W&B is waiting for a login: run `wandb login`, or add `--debug`. |
| `Address already in use` | Another run (or a crashed one) uses the port: kill old `async_sac_state_sim.py` processes, or pass `--port 7000` (sweep: `--base_port 7000`). |
| `sweep.py` says a run FAILED | Read `logs/<sweep name>/<cond>_s<seed>.learner.log` and `.actor.log`. |
| Rendering errors (`EGL`, `gladLoadGL`) | `export MUJOCO_GL=osmesa` (install `libosmesa6`), or run on a machine with an NVIDIA driver. |
| GPU out of memory with many runs | `run.sh` already limits each JAX process to 5% of GPU memory. Use fewer parallel runs: `--jobs 2`. |
| Warnings about Gym being unmaintained, NumPy 2, `os.fork()`, oneDNN | Expected; they do not affect the results. |
| Numbers differ slightly from the report | Training on GPU is not bit-exact. Expect the same trends and differences within the reported ± std over seeds. |

---

## 8. Credits

- **Base code:** SERL (Luo et al., 2024), <https://github.com/rail-berkeley/serl>, MIT license (`LICENSE.serl`).
- **Our additions:**
  - the cup task and context rule (`panda_pick_place_cup_gym_env.py`);
  - all safety layers (`safety_wrappers.py`);
  - the takeover penalty, lockstep training and fine-tuning support (`async_sac_state_sim.py`);
  - everything in `experiments/` except the training script skeleton.
