#!/usr/bin/env python3
"""When each native strand pairing forms during folding.

Source: 14_stopnative_rerun/scripts/pairing_order.py of the lab project, copied unchanged except for paths.

Per folding run and native pairing: the first frame from which the pairing stays formed for 50 τ (5 frames of 10 τ),
its time and the Q of that frame (Q = fraction of the domain's native contacts formed, as everywhere). A pairing is
formed when more than half of its register pairs are within 6.5 Å (analyze_strands.py q_). A run in which the pairing
never stays formed for 50 τ has no value (NaN): for β7–β10 these are the runs that end half zipped or unfolded.

Why not a binned Q½ (first Q bin where P(formed | Q) >= 0.5): with frames every 10 τ, the fastest runs have fewer
than 5 frames in the intermediate Q bins, so every pairing of such a run lands in the native bin (Q½ ≈ 0.93; 2–5 of 30
Rli1 runs at λ 0). The per-frame value has no bins.

Models, T 1.05, 30 runs per protein (10 unfolded starts × 3 seeds), the same protocol:
    L000   no non-native attraction (λ 0), runs/{sce,pab}_L000
    H100   hydrophobic non-native attraction (λ 1), runs/{sce,pab}_H100

Outputs (results/):
    pairing_order_runs.csv      one row per model x protein x run x pairing: t_form (τ), Q_form, t_N (time the run
                                folded: the stop rule's native state, fold_runs.csv t_N_stop, which
                                every run that folds holds for 500 τ; NaN if it never did) and
                                dt = t_form - t_N (time of formation relative to folding)
    pairing_order_avg.csv       average folding trajectory: runs that fold, aligned at t_N; mean, 25th and 75th
                                percentile of Q over runs at each 10 τ step of t - t_N (steps where >= 10 runs have a
                                frame), per model x protein

Usage (from the simulations folder, after analyze_strands.py frames + fold):
    python scripts/pairing_order.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, RUNS  # noqa: E402

OUT = RESULTS
SETS = {"L000": RUNS, "H100": RUNS}                 # per-frame tables: RUNS/<system>_<model>/<run>_frames.csv.gz
FOLD = {"L000": RESULTS / "fold_runs.csv", "H100": RESULTS / "fold_runs.csv"}
GRID = np.arange(-10000, 501, 10.0)                 # t - t_N (τ)
MIN_RUNS = 10
PAIRINGS = ["b11-b12", "b9-b10", "b8-b9", "b5-b6", "b7-b11", "b7-b10", "b6-b12"]
HOLD_TAU = 50.0


def formation(d: pd.DataFrame, k: str) -> tuple[float, float]:
    """(t, Q) of the first frame from which pairing k stays formed for HOLD_TAU; NaNs if it never does."""
    n = int(round(HOLD_TAU / (d.time_tau.iloc[1] - d.time_tau.iloc[0])))
    formed = (d[f"q_{k}"] > 0.5).values.astype(int)
    ok = np.flatnonzero(np.convolve(formed, np.ones(n, int), "valid") == n)
    if not len(ok):
        return np.nan, np.nan
    return float(d.time_tau.iloc[ok[0]]), float(d.Q.iloc[ok[0]])


def main() -> None:
    rows, avg = [], []
    for model, data in SETS.items():
        fr = pd.read_csv(FOLD[model])
        fr = fr[fr.model == model]
        tN = {(r.system, re.search(r"(s\d+_\d+)", r.run).group(1)): (r.t_N_stop if r.reached_N_stop else np.nan)
              for r in fr.itertuples()}
        for s in ("sce", "pab"):
            files = sorted((data / f"{s}_{model}").glob("*_frames.csv.gz"))
            assert len(files) == 30, (model, s, len(files))
            Qs = []
            for f in files:
                d = pd.read_csv(f)
                run = re.search(r"(s\d+_\d+)", f.name).group(1)
                t_n = tN[(s, run)]
                for k in PAIRINGS:
                    t, q = formation(d, k)
                    rows.append(dict(model=model, system=s, run=run, pairing=k, t_form=t, Q_form=q, t_N=t_n,
                                     dt=t - t_n))
                if np.isfinite(t_n):
                    Qs.append(np.interp(GRID, d.time_tau.values - t_n, d.Q.values, left=np.nan, right=np.nan))
            Qs = np.array(Qs)
            n = (~np.isnan(Qs)).sum(0)
            keep = n >= MIN_RUNS
            with np.errstate(all="ignore"):
                mean, lo, hi = np.nanmean(Qs, 0), np.nanpercentile(Qs, 25, 0), np.nanpercentile(Qs, 75, 0)
            avg += [dict(model=model, system=s, t_rel=t, Q_mean=a, Q_q25=b, Q_q75=c, n_runs=int(m))
                    for t, a, b, c, m, ok in zip(GRID, mean, lo, hi, n, keep) if ok]
    R = pd.DataFrame(rows)
    R.round(4).to_csv(OUT / "pairing_order_runs.csv", index=False)
    pd.DataFrame(avg).round(4).to_csv(OUT / "pairing_order_avg.csv", index=False)

    pd.set_option("display.width", 160)
    for m, gm in R.groupby("model", sort=False):
        w = gm.pivot_table(index=["system", "run"], columns="pairing", values="Q_form")
        dt = gm.pivot_table(index=["system", "run"], columns="pairing", values="dt")
        print(f"\n{m}: median Q at formation (runs where it forms); median time of formation relative to folding (τ)")
        print(pd.concat([w.groupby("system").median().T.round(3).loc[PAIRINGS],
                         w.groupby("system").count().T.add_prefix("n_").loc[PAIRINGS],
                         dt.groupby("system").median().T.round(0).add_prefix("dt_").loc[PAIRINGS],
                         dt.groupby("system").count().T.add_prefix("n_dt_").loc[PAIRINGS]], axis=1))
        t = gm.pivot_table(index=["system", "run"], columns="pairing", values="t_form")
        for s in ("sce", "pab"):
            h = t.loc[s].dropna(subset=["b7-b10", "b9-b10"])
            print(f"  {s}: β7–β10 forms after β9–β10 in {(h['b7-b10'] > h['b9-b10']).sum()} of {len(h)} runs")
    print("\n ", OUT / "pairing_order_runs.csv", "\n ", OUT / "pairing_order_avg.csv")


if __name__ == "__main__":
    main()
