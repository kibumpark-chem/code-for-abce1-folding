#!/usr/bin/env python3
"""Hold and release of the b11-b12 hairpin and its two controls (runs/*_H100_hold, *_H100_timed, *_H100_holdA10)
against the no-hold H100 runs (runs/*_H100).

Source: 10_hold_release/scripts/hold_compare.py of the lab project, copied unchanged except for paths (the runs of all
conditions in one fold_runs.csv), the summary plot (hold.png), which is left out, and one added table (nohold_runs.csv,
the per-run rows of the no-hold runs that paper_numbers.py reads).

Conditions, 30 runs per system each from the same 10 starts x 3 seeds:
    no hold    H100
    hold       b11-b12 held until b7-b10 forms (H100_hold)
    timed      b11-b12 held, released at the release time of another hold run, not on b7-b10 (H100_timed)
    a10 hold   helix a10 and the a10-a11 loop held until b7-b10 forms (H100_holdA10); see make_controls.py
Run analyze_strands.py frames + fold first. Per system and condition:
    folded      runs that reached the stop rule's native state (500 tau in N) within 4e4 tau; Fisher exact p against
                no hold and, for the controls, against hold
    t_N_stop    Kaplan-Meier median with a 95 % bootstrap interval, RMST up to 4e4 tau, log-rank p (against no hold and
                hold); ratio no hold / condition of both (> 1: faster than no hold) with bootstrap intervals, and the
                interaction (sce ratio / pab ratio) with its interval and the bootstrap share <= 1 (one-sided p)
    route       which of b7-b10 and b7-b11 forms first (formed, q > 0.5, for 5 frames = 50 tau in a row), runs and
                folded runs per route
    trap time   time with b7 on b11 and b7-b10 incomplete (cored macrostates Xn or half), and in X, before the first N
Per held run: release time and reason, b7-b10 formations during the hold (stretches of frames with q > 0.5), formed
pairings at the release, time from the release to the native stop, Xn / half and X time after the release, end state,
and the outcome of the no-hold run with the same start and seed.
-> results/hold_runs.csv, nohold_runs.csv, hold_compare.csv, hold_routes.csv

Usage (from the simulations folder): python scripts/hold_compare.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import CensoredData, fisher_exact, logrank  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_strands as ns  # noqa: E402
from common import NBOOT, RESULTS, ROOT, ci, rmst  # noqa: E402

P = ROOT
OUT = RESULTS
MODELS = {"H100": "no hold", "H100_hold": "hold", "H100_timed": "timed", "H100_holdA10": "a10 hold"}
CONDS = ["no hold", "hold", "timed", "a10 hold"]
RUN_FRAMES = 5                                       # route: formed for 5 frames (50 tau) in a row
M = {k: ns.MACROS.index(k) for k in ns.MACROS}


def runs() -> pd.DataFrame:
    """fold_runs.csv rows of the four conditions at T 1.05, with the stop rule's time to N (censored at the cap)."""
    d = pd.read_csv(OUT / "fold_runs.csv")
    d = d[d.model.isin(list(MODELS)) & (d["T"].round(2) == 1.05)].copy()
    d["cond"] = d.model.map(MODELS)
    d["key"] = d.run.str.extract(r"/(s\d\d_\d+)$", expand=False)
    d["t"] = np.where(d.reached_N_stop, d.t_N_stop, d.length_tau)
    return d.reset_index(drop=True)


def labels(run: str) -> tuple[pd.DataFrame, np.ndarray, float]:
    d = pd.read_csv(ns.suf(P / run, "_frames.csv.gz"))
    meta = json.loads(ns.suf(P / run, ".json").read_text())
    frame_tau = round(meta["traj_every"] * meta["dt"], 3)
    return d, ns.cored(ns.macro_labels(d), frame_tau), frame_tau


def first_formed(d: pd.DataFrame, pairing: str) -> float:
    f = ns.formed(d[f"q_{pairing}"].values).astype(int)
    ok = np.convolve(f, np.ones(RUN_FRAMES, int), "valid") == RUN_FRAMES
    return float(d.time_tau.values[np.argmax(ok)]) if ok.any() else np.inf


def per_run(r) -> dict:
    d, lab, ft = labels(r.run)
    t = d.time_tau.values
    iN = int(np.argmax(lab == M["N"])) if (lab == M["N"]).any() else len(lab)
    a, b = first_formed(d, "b7-b10"), first_formed(d, "b7-b11")
    row = dict(run=r.run, cond=r.cond, system=r.system, key=r.key, folded=bool(r.reached_N_stop), t=r.t,
               route="b10 first" if a < b else "b11 first" if b < a else "neither",
               t_Xn_half_before_N=np.isin(lab[:iN], [M["Xn"], M["half"]]).sum() * ft,
               t_X_before_N=(lab[:iN] == M["X"]).sum() * ft, end_state=r.end_state)
    if r.cond == "no hold":
        return row
    done = ns.suf(P / r.run, "_done.txt").read_text()
    meta = json.loads(ns.suf(P / r.run, ".json").read_text())
    m = re.search(r"released at step (\d+) \((.+?)\)", done)
    t_rel = int(m.group(1)) * meta["dt"] if m else np.nan
    held = t < t_rel
    q = ns.formed(d["q_b7-b10"].values[held]).astype(np.int8)
    i = max(int(np.searchsorted(t, t_rel)) - 1, 0)
    after = slice(i + 1, iN)
    formed = [c[2:] for c in d.columns if c.startswith("q_") and d[c].iloc[i] > 0.5]
    return row | dict(hold=meta["hold"], t_release=t_rel, release=m.group(2) if m else "never",
                      b7b10_formations_in_hold=int((np.diff(np.r_[0, q]) == 1).sum()),
                      state_at_release=ns.MACROS[lab[i]], b7b10_at_release="b7-b10" in formed,
                      formed_at_release=" ".join(formed),
                      t_release_to_N_stop=r.t - t_rel if r.reached_N_stop else np.nan,
                      t_Xn_half_after_release=np.isin(lab[after], [M["Xn"], M["half"]]).sum() * ft,
                      t_X_after_release=(lab[after] == M["X"]).sum() * ft)


def tests(t1, e1, t0, e0) -> tuple[float, float]:
    """Fisher exact p of folded counts and log-rank p of the times, set 1 against set 0."""
    return (fisher_exact([[e1.sum(), (~e1).sum()], [e0.sum(), (~e0).sum()]]).pvalue,
            logrank(CensoredData(uncensored=t1[e1], right=t1[~e1]),
                    CensoredData(uncensored=t0[e0], right=t0[~e0])).pvalue)


def compare(df: pd.DataFrame) -> pd.DataFrame:
    sets = {(s, c): (g.t.values, g.folded.values.astype(bool)) for (s, c), g in df.groupby(["system", "cond"])}
    conds = [c for c in CONDS if all((s, c) in sets for s in ("sce", "pab"))]
    treat = [c for c in conds if c != "no hold"]
    lim = [t.max() for t, e in sets.values() if not e.all()]
    h = min(lim) if lim else max(t.max() for t, _ in sets.values())
    R = {k: rmst(t, e, h) for k, (t, e) in sets.items()}
    Med = {k: ns.km_median(t, e) for k, (t, e) in sets.items()}
    rng = np.random.default_rng(1)
    boot = []
    for _ in range(NBOOT):
        rb, mb = {}, {}
        for k, (t, e) in sets.items():
            i = rng.integers(len(t), size=len(t))
            rb[k], mb[k] = rmst(t[i], e[i], h), ns.km_median(t[i], e[i])
        with np.errstate(divide="ignore", invalid="ignore"):
            boot.append({f"{x}_{s}_{c}": np.float64(y[s, "no hold"]) / y[s, c]
                         for s in ("sce", "pab") for c in treat for x, y in (("rmst", rb), ("med", mb))})
    boot = pd.DataFrame(boot)
    rows = []
    for s in ("sce", "pab"):
        for c in conds:
            t1, e1 = sets[s, c]
            g = df[(df.system == s) & (df.cond == c)]
            lo, hi = ns.km_interval(t1, e1)
            row = dict(system=s, cond=c, horizon=h, folded=f"{e1.sum()}/{len(e1)}", med=Med[s, c], med_lo=lo,
                       med_hi=hi, rmst=R[s, c], runs_Xn_half_before_N=int((g.t_Xn_half_before_N > 0).sum()),
                       mean_t_Xn_half_before_N=g.t_Xn_half_before_N.mean(), mean_t_X_before_N=g.t_X_before_N.mean(),
                       end_states_not_folded=" ".join(f"{a}:{b}" for a, b in
                                                      g.end_state[~g.folded].value_counts().items()))
            if c != "no hold":
                row["fisher_p"], row["logrank_p"] = tests(t1, e1, *sets[s, "no hold"])
                if c != "hold":
                    row["fisher_p_vs_hold"], row["logrank_p_vs_hold"] = tests(t1, e1, *sets[s, "hold"])
                for x, y in (("med", Med), ("rmst", R)):
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ratio = {z: np.float64(y[z, "no hold"]) / y[z, c] for z in ("sce", "pab")}
                        inter = boot[f"{x}_sce_{c}"] / boot[f"{x}_pab_{c}"]
                    b, ib = ci(boot[f"{x}_{s}_{c}"]), ci(inter)
                    row |= {f"{x}_ratio": ratio[s], f"{x}_ratio_lo": b[0], f"{x}_ratio_hi": b[1],
                            f"{x}_inter": ratio["sce"] / ratio["pab"], f"{x}_inter_lo": ib[0],
                            f"{x}_inter_hi": ib[1], f"{x}_inter_p": (inter.dropna() <= 1).mean()}
                rel = g.t_release.values
                other = df[(df.system != s) & (df.cond == c)].t_release.values
                row |= dict(released_by_b7b10=int((g.release == "b7-b10 formed").sum()),
                            released_by_timeout=int((g.release == "hold-max").sum()),
                            b7b10_at_release=int(g.b7b10_at_release.sum()), median_t_release=np.median(rel),
                            t_release_q25=np.quantile(rel, 0.25), t_release_q75=np.quantile(rel, 0.75),
                            logrank_p_release_sce_vs_pab=logrank(CensoredData(uncensored=rel),
                                                                 CensoredData(uncensored=other)).pvalue,
                            median_b7b10_formations_in_hold=g.b7b10_formations_in_hold.median(),
                            median_t_release_to_N_stop=g.t_release_to_N_stop.median())
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.DataFrame([per_run(r) for r in runs().itertuples()])
    nohold = df[df.cond == "no hold"].set_index(["system", "key"])
    held = df[df.cond != "no hold"].copy()
    held["no_hold_folded"] = [nohold.loc[(s, k), "folded"] for s, k in zip(held.system, held.key)]
    held["no_hold_t"] = [nohold.loc[(s, k), "t"] for s, k in zip(held.system, held.key)]
    held.round(1).to_csv(OUT / "hold_runs.csv", index=False)
    df[df.cond == "no hold"].round(1).to_csv(OUT / "nohold_runs.csv", index=False)
    routes = (df.groupby(["system", "cond", "route"]).folded.agg(runs="count", folded="sum").reset_index())
    routes.to_csv(OUT / "hold_routes.csv", index=False)
    s = compare(df)
    s.round(4).to_csv(OUT / "hold_compare.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 60, "display.max_colwidth", 40):
        print(s.set_index(["system", "cond"]).round(3).T.to_string())
        print(routes.to_string(index=False))


if __name__ == "__main__":
    main()
