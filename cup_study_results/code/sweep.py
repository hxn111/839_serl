"""Run the study: every condition x every seed, a few runs at a time.

  python sweep.py                       # start (or resume) the full sweep
  python sweep.py --status              # what is done / running / waiting
  python sweep.py --jobs 3 --env_steps 300000 --seeds 0 1 2 --conds a2 c2

Each run is a learner + actor pair launched through run.sh, in lockstep
(--lockstep_utd 1: one learner update per env step, whatever the machine
load), for --env_steps env steps. Runs are ordered seed by seed (seed 0 of
every condition first), so partial results are always balanced.

Output:
  checkpoints/sweep/<cond>_s<seed>/       checkpoints (every 20k updates + final)
  logs/sweep/<cond>_s<seed>.{learner,actor}.log
  logs/sweep/sweep.log                    start / finish / failure of each run
  W&B project serl_dev, runs named <cond>_s<seed>_<date_time>

A run is done when its checkpoints/sweep/<cond>_s<seed>/DONE file exists;
rerunning sweep.py skips done runs and restarts unfinished ones from scratch.
Stop everything with Ctrl+C (or kill the sweep process): it stops its runs.
"""

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CONDS = ["a1", "a2", "b1", "b2", "c1", "c2"]

p = argparse.ArgumentParser()
p.add_argument("--conds", nargs="+", default=CONDS)
p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
p.add_argument("--env_steps", type=int, default=400_000)
p.add_argument("--jobs", type=int, default=4, help="Runs at the same time.")
p.add_argument("--base_port", type=int, default=6000)
p.add_argument("--status", action="store_true")
p.add_argument("--debug", action="store_true", help="No W&B (for testing the sweep).")
args = p.parse_args()

CKPT = os.path.join(HERE, "checkpoints", "sweep")
LOGS = os.path.join(HERE, "logs", "sweep")
os.makedirs(CKPT, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)

runs = [(c, s) for s in args.seeds for c in args.conds]
name = lambda c, s: f"{c}_s{s}"
done = lambda c, s: os.path.exists(os.path.join(CKPT, name(c, s), "DONE"))


def log(msg):
    line = time.strftime("%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(LOGS, "sweep.log"), "a") as f:
        f.write(line + "\n")


def progress(c, s):
    """Last env step the actor's progress bar shows."""
    try:
        with open(os.path.join(LOGS, name(c, s) + ".actor.log"), "rb") as f:
            f.seek(max(0, os.path.getsize(f.name) - 4000))
            tail = f.read().decode(errors="ignore")
        import re

        m = re.findall(r"(\d+)/\d+ \[", tail)
        return int(m[-1]) if m else 0
    except OSError:
        return 0


if args.status:
    for c, s in runs:
        st = "done" if done(c, s) else (
            f"{progress(c, s) / args.env_steps:4.0%}" if os.path.exists(
                os.path.join(LOGS, name(c, s) + ".actor.log")) else "waiting")
        print(f"{name(c, s):8s} {st}")
    sys.exit()


def start(c, s, slot):
    n = name(c, s)
    ck = os.path.join(CKPT, n)
    shutil.rmtree(ck, ignore_errors=True)  # unfinished earlier attempt
    port = args.base_port + 10 * slot
    common = ["--seed", str(s), "--port", str(port), "--lockstep_utd", "1",
              "--exp_name", n, "--eval_period", "20000"] + (["--debug"] if args.debug else [])
    procs = {}
    for role, extra in (
        ("learner", ["--max_steps", str(args.env_steps - 1000), "--checkpoint_path", ck]),
        ("actor", ["--max_steps", str(args.env_steps)]),
    ):
        f = open(os.path.join(LOGS, f"{n}.{role}.log"), "w")
        procs[role] = subprocess.Popen(
            ["bash", os.path.join(HERE, "run.sh"), c, role, *common, *extra],
            stdout=f, stderr=subprocess.STDOUT, cwd=HERE, start_new_session=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        if role == "learner":
            time.sleep(10)
    log(f"start {n} (port {port})")
    return {"cond": c, "seed": s, "slot": slot, "procs": procs, "t0": time.time(),
            "learner_end": None}


def kill(run):
    for pr in run["procs"].values():
        if pr.poll() is None:
            try:
                os.killpg(pr.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


active = []


def stop_all(*_):
    log("sweep stopped; stopping its runs")
    for r in active:
        kill(r)
    sys.exit(1)


signal.signal(signal.SIGINT, stop_all)
signal.signal(signal.SIGTERM, stop_all)

todo = [r for r in runs if not done(*r)]
log(f"sweep: {len(todo)} of {len(runs)} runs to do, {args.jobs} at a time, "
    f"{args.env_steps} env steps each")
while todo or active:
    while todo and len(active) < args.jobs:
        free = min(set(range(args.jobs)) - {r["slot"] for r in active})
        active.append(start(*todo.pop(0), free))
    time.sleep(15)
    for r in list(active):
        n = name(r["cond"], r["seed"])
        L, A = r["procs"]["learner"].poll(), r["procs"]["actor"].poll()
        if L is not None and r["learner_end"] is None:
            r["learner_end"] = time.time()
        finished = L == 0 and (A is not None or time.time() - r["learner_end"] > 120)
        failed = (L not in (None, 0)) or (A not in (None, 0) and L is None)
        if finished:
            kill(r)  # actor may still be draining its last steps
            open(os.path.join(CKPT, n, "DONE"), "w").close()
            log(f"done  {n} in {(time.time() - r['t0']) / 3600:.1f} h")
            active.remove(r)
        elif failed:
            kill(r)
            log(f"FAILED {n} (learner exit {L}, actor exit {A}); see logs/sweep/{n}.*.log")
            active.remove(r)
log("sweep finished")
