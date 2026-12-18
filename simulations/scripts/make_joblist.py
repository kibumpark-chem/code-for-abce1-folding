#!/usr/bin/env python3
"""Folding job lists (lines for run_batch_gpu.sbatch / run_batch_local.sh).

Source: 08_nonnative/scripts/make_joblist.py of the lab project, copied unchanged except for the paths of the starts,
models and runs (runs/<system>_<model><tag>/sNN_seed).

Starts are the high-T unfolded structures (inputs/unfolded_starts/<system>_sNN.pdb; Q <= 0.14), the same for every
model, each used --per-start times with seeds 40NN + 10 k (k = 0, 1, ...). DCD every 10 tau. The paper's lists are
written one seed block at a time (--per-start 1 --first k, k = 0, 1, 2) with the stop rule "--stop-native --stop-hold
100" (stop 500 tau after the native state, b7 in and edge docked, is reached), e.g.

    for k in 0 1 2; do python scripts/make_joblist.py --system sce --T 1.05 --models H100 --per-start 1 --first $k \\
        --stop "--stop-native --stop-hold 100"; done > joblists/sce_H100.txt

--dir is the folder the runs are written to (default runs), --model-dir the folder of the models (default models), --tag
is appended to the condition folder name and --extra to the run_folding.py arguments (hold runs: --tag _hold --extra
"--hold 289-307 --release-on b7-b10 --release-hold 10 --hold-max 20000000"). The default --stop (Q > 0.75 for 2000 tau)
is the lab project's earlier rule and is not used in the paper.
"""

import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--system", choices=["sce", "pab"], required=True)
ap.add_argument("--T", type=float, required=True)
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--per-start", type=int, default=3)
ap.add_argument("--first", type=int, default=0, help="first k (seed block) to write")
ap.add_argument("--cap", type=int, default=80000000, help="max steps (8e7 = 4e4 tau)")
ap.add_argument("--dir", default="runs", help="folder of the runs, relative to the simulations folder")
ap.add_argument("--stop", default="--stop-q-above 0.75 --stop-hold 400", help="run_folding.py stop arguments")
ap.add_argument("--model-dir", default="models", help="folder of the models")
ap.add_argument("--tag", default="", help="suffix of the run folder name")
ap.add_argument("--extra", default="", help="more run_folding.py arguments")
a = ap.parse_args()
md = a.model_dir
args = a.stop + (f" {a.extra}" if a.extra else "")
unf = f"inputs/unfolded_starts/{a.system}"
print(f"# {a.system} folding at T {a.T:.2f}, models {' '.join(a.models)}; starts {unf}_sNN.pdb, seeds 40NN+10k, "
      f"cap {a.cap} steps, stop: {a.stop}" + (f", extra: {a.extra}" if a.extra else ""))
for m in a.models:
    for k in range(a.first, a.first + a.per_start):
        for s in range(1, 11):
            seed = 4000 + s + 10 * k
            out = f"{a.dir}/{a.system}_{m}{a.tag}/s{s:02d}_{seed}"
            print(f"{out} {a.T:.2f} {seed} {unf}_s{s:02d}.pdb {a.cap} {args} "
                  f"--report-every 10000 --traj-every 20000 --model {md}/{a.system}_{m}")
