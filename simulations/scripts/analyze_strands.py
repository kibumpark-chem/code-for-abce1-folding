#!/usr/bin/env python3
"""Native strand pairings and non-native strand contacts in the folding runs (manuscript numbering b5-b12).

Source: 08_nonnative/scripts/nn_strands.py of the lab project, copied unchanged except for paths and imports, the run
layout (one folder per condition, the per-frame table next to its run, one results folder for all run sets) and two
guards that let fold / episodes run from the shipped per-frame tables when the trajectories (.dcd) are absent.

Per DCD frame (-> <run>_frames.csv.gz, next to the run's other files):
    Q            native-contact Q (r <= 1.2 r0), as run_folding.py
    q_<X-Y>      native pairing: share of its register pairs (native CA-CA < 6 A, inputs/strand_pairings.csv) within
                 6.5 A; formed = q > 0.5, more than half of the pairs. Pairings b5-b6, b6-b12 (edge), b11-b12, b7-b11,
                 b7-b10, b9-b10, b8-b9 (core); sheet order b5 b6 b12 b11 b7 b10 b9 b8
    m_<X-Y>      contact of any two strands, register-free: share of the shorter strand's DSSP residues whose nearest
                 C-alpha in the other strand (DSSP +- 1) is within 6.5 A. For a native pairing m ~ 1 whatever the
                 register; for strands that are not neighbours in the native sheet m > 0 means non-native pairing.
                 m_b10-b11 is the b10-b11 mispairing (native m = 0: b7 sits between them, nearest b10-b11 CA 9.1 A)
    E_nonnative  from the run CSV at the frame's time (eps), when present
Mispaired (X) = m_b10-b11 >= 0.6, i.e. at least 3 of b10's 5 residues against b11.
An earlier version used formed = q >= 0.5; b7-b10 has 6 register pairs in sce and 7 in pab, so that rule counted sce's
half-zipped b7-b10 (3 of 6 pairs) as formed and pab's (3 of 7) not.

Macrostates per frame (MACROS, macro_labels), first match wins from the top:
    N      b7 on b10 and b11 and the edge docked (b5-b6 and b6-b12)
    core   b7 on b10 and b11, edge not docked
    Xn     b10-b11 mispaired with b7 on b11 (near-native: b10 has slid onto b11's free N-terminal end, b7-b10 broken;
           the "b3 left out" trap of the plain Go model)
    X      b10-b11 mispaired, b7 not on b11 (mostly b7 on neither: the early mispairing that keeps b7 out)
    half   b7 on b11 and b9-b10 formed, b7-b10 half zipped (at least one, at most half of its register pairs): b7's
           N-terminal end and the b6-b7 loop off b10's N-terminal end, the near-native trap
    b7b11  b7 on b11 only;   b7b10  b7 on b10 only
    U      no long-range sheet pairing (b6-b12, b7-b11, b7-b10, b9-b10, b8-b9 all unformed)
    C      the rest: some long-range pairing (mostly the C-terminal b8-b9-b10 sheet), b7 on neither
Coring (cored): a visit to b7 in (core or N), then to N, that lasts less than T_CORE = 50 tau takes the label of the
frame before it, so a brief crossing of the formed threshold (in 09 mostly from the half-zipped trap, which crosses
into N for single frames) does not count as insertion or folding (dynamical coring, Nagel et al. 2019 JCP 150:094111).

Runs are read from RUNS/<condition>/<run>.json (environment variable RUNS, default runs/): the folding runs in one
folder per condition (<system>_<model>[_tag]), the temperature scan in temperature_scan/; unfolding/ is skipped. Tables
are written to RESULTS (default results/). Both are relative to the simulations folder. Model names:
<system>_<L|H|A><100 lam>[_no10-11], L beta pairs, H hydrophobic pairs, A all pairs (build_model.py --pairs); the
condition folder may add a tag (sce_H100_hold -> model H100_hold).

Usage (from the simulations folder):
    python scripts/analyze_strands.py frames [--procs 16]   (needs the .dcd)
    python scripts/analyze_strands.py tscan    -> results/tscan_summary.csv
    python scripts/analyze_strands.py fold     -> results/fold_runs.csv, fold_summary.csv
    python scripts/analyze_strands.py episodes -> results/episodes.csv (after fold)
fold_runs.csv: per run the first time of Q >= 0.75, of b7 in (on b10 and b11) and of N (cored labels), time mispaired
and half zipped before them, the end state (commonest macrostate of the last 1000 tau) and, for runs with
run_folding.py --stop-native, the time the stop rule's native state began (t_N_stop). fold_summary.csv: per model,
Kaplan-Meier medians (runs that never get there censored at their length) with 95 % bootstrap intervals over runs.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import mdtraj as md
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_model import FIRST, strands  # noqa: E402
from common import RESULTS, ROOT, RUNS  # noqa: E402
from run_folding import native_contacts, suf  # noqa: E402

P = ROOT
N = RUNS
OUT = RESULTS
FIRST_RES = 78                                               # sce and pab (trap_contacts.py); per system: FIRST
NATIVE = ["b5-b6", "b6-b12", "b11-b12", "b7-b11", "b7-b10", "b9-b10", "b8-b9"]
EDGE, CORE = NATIVE[:2], NATIVE[2:]
STRANDS = [f"b{k}" for k in range(5, 13)]
SPAIRS = [f"{a}-{b}" for a, b in itertools.combinations(STRANDS, 2)]
NONNATIVE = [p for p in SPAIRS if p not in NATIVE]
FORMED, MIS, Q_FOLD, T_CORE = 0.5, 0.6, 0.75, 50.0
MACROS = ["U", "C", "X", "Xn", "b7b11", "b7b10", "half", "core", "N"]
OLD = {f"b{k}": f"b{k + 4}" for k in range(1, 9)}           # NBD1-local DSSP name -> manuscript name
PAIRS = {"L": "beta", "H": "hyd", "A": "all"}                # model-name prefix -> build_model.py --pairs


def register_pairs() -> dict[str, dict[str, np.ndarray]]:
    d = pd.read_csv(P / "inputs" / "strand_pairings.csv")
    out = {}
    for s, g in d.groupby("system"):
        out[s] = {"-".join(OLD[x] for x in r.pairing.split("-")):
                  np.array([[int(a) - FIRST[s] for a in p.split("-")] for p in r.register_pairs.split()])
                  for r in g.itertuples()}
    return out


def model_info(model: str) -> dict:
    # model path as given to run_folding.py: models/<name> (this repository) or <NN>_<folder>/01_model/<name> (the
    # lab project); optional _sw<segment> / _lig<eps>: model variants of the lab project, not in the paper
    m = re.match(r"(?:\d\d_\w+/01_model|models)/(sce|pab|sso|hsa)_([LHA])(\d{3})(_no[\d-]+)?(_sw\w+?)?(_lig\d+)?$",
                 model)
    return dict(system=m.group(1), pairs=PAIRS[m.group(2)], lam=int(m.group(3)) / 100,
                variant=(m.group(4) or "")[1:] or "full",
                model=f"{m.group(2)}{m.group(3)}{m.group(4) or ''}{m.group(5) or ''}{m.group(6) or ''}")


def runs(kinds=("tscan", "fold")) -> list[dict]:
    out = []
    for js in sorted(glob.glob(str(N / "*" / "*.json"))):
        prefix = Path(js).with_suffix("")
        if prefix.parent.name == "unfolding":
            continue                                 # unfolding runs (run_unfolding.py) are not analysed here
        table = suf(prefix, "_frames.csv.gz")
        if not ((suf(prefix, ".dcd").exists() or table.exists()) and suf(prefix, "_done.txt").exists()):
            continue                                 # (shipped runs: per-frame table without the trajectory)
        meta = json.loads(Path(js).read_text())
        rel = str(prefix.relative_to(P))
        kind = "tscan" if prefix.parent.name == "temperature_scan" else "fold"
        if kind not in kinds:
            continue
        info = model_info(meta["model"])
        folder, base = prefix.parent.name, f"{info['system']}_{info['model']}"
        if folder.startswith(base):                  # condition tag after the model, e.g. sce_H100_timed -> H100_timed
            info["model"] += folder[len(base):]
        out.append(dict(run=rel, kind=kind, T=round(meta["temperature"], 3), seed=meta["seed"], dt=meta["dt"],
                        traj_every=meta["traj_every"], frame_tau=round(meta["traj_every"] * meta["dt"], 3),
                        model_path=meta["model"], **info))
    return out


def strand_beads(system: str) -> tuple[dict, dict]:
    st, f = strands(system), FIRST[system]
    core = {k: np.arange(a, b + 1) - f for k, (a, b) in st.items()}
    wide = {k: np.arange(a - 1, b + 2) - f for k, (a, b) in st.items()}
    return core, wide


def contact_m(x: np.ndarray, core: dict, wide: dict, a: str, b: str) -> np.ndarray:
    """x: frames x beads x 3 (A). Register-free contact of strands a and b (see module doc)."""
    if len(core[b]) < len(core[a]):
        a, b = b, a
    d = np.linalg.norm(x[:, core[a]][:, :, None] - x[:, wide[b]][:, None], axis=3).min(2)
    return (d < 6.5).mean(1)


def frames(r: dict) -> str:
    dst = suf(P / r["run"], "_frames.csv.gz")
    dcd = P / (r["run"] + ".dcd")
    if dst.exists() and (not dcd.exists() or dst.stat().st_mtime > dcd.stat().st_mtime):
        return f"skip {r['run']}"
    model = P / r["model_path"]
    tr = md.load(str(dcd), top=str(suf(model, ".gro")))
    cp, r0 = native_contacts(suf(model, ".xml"))
    x = tr.xyz * 10
    df = pd.DataFrame({"time_tau": (np.arange(tr.n_frames) + 1) * r["traj_every"] * r["dt"]})
    df["Q"] = (md.compute_distances(tr, cp) <= 1.2 * r0).mean(1)
    for k, pairs in register_pairs()[r["system"]].items():
        df[f"q_{k}"] = (md.compute_distances(tr, pairs) * 10 <= 6.5).mean(1)
    core, wide = strand_beads(r["system"])
    for p in SPAIRS:
        df[f"m_{p}"] = contact_m(x, core, wide, *p.split("-"))
    csv = pd.read_csv(P / (r["run"] + ".csv"))
    if "E_nonnative" in csv:
        idx = np.searchsorted(csv.time_tau.values, df.time_tau.values - 1e-6).clip(0, len(csv) - 1)
        df["E_nonnative"] = csv.E_nonnative.values[idx]
    df.round(4).to_csv(dst, index=False)
    return f"{tr.n_frames:6d} frames {r['run']}"


def load(r: dict) -> pd.DataFrame:
    return pd.read_csv(suf(P / r["run"], "_frames.csv.gz"))


def formed(q) -> np.ndarray:
    """More than half of the pairing's register pairs in contact."""
    return np.asarray(q) > FORMED


def macro_labels(d: pd.DataFrame) -> np.ndarray:
    f = {k[2:]: formed(d[k].values) for k in d.columns if k.startswith("q_")}
    mis = d["m_b10-b11"].values >= MIS
    both = f["b7-b11"] & f["b7-b10"]
    m = np.full(len(d), MACROS.index("C"))
    m[~(f["b6-b12"] | f["b7-b11"] | f["b7-b10"] | f["b9-b10"] | f["b8-b9"])] = MACROS.index("U")
    m[f["b7-b10"] & ~f["b7-b11"]] = MACROS.index("b7b10")
    m[f["b7-b11"] & ~f["b7-b10"]] = MACROS.index("b7b11")
    m[f["b7-b11"] & f["b9-b10"] & ~f["b7-b10"] & (d["q_b7-b10"].values > 0)] = MACROS.index("half")
    m[mis & ~f["b7-b11"]] = MACROS.index("X")
    m[mis & f["b7-b11"] & ~f["b7-b10"]] = MACROS.index("Xn")
    m[both] = MACROS.index("core")
    m[both & f["b5-b6"] & f["b6-b12"]] = MACROS.index("N")
    return m


def cored(lab: np.ndarray, frame_tau: float) -> np.ndarray:
    """Visits to b7 in (core or N), then to N, shorter than T_CORE take the label of the frame before them."""
    n = int(round(T_CORE / frame_tau))
    out = lab.copy()
    for group in ([MACROS.index("core"), MACROS.index("N")], [MACROS.index("N")]):
        e = np.flatnonzero(np.diff(np.r_[0, np.isin(out, group).astype(np.int8), 0]))
        for a, b in zip(e[::2], e[1::2]):
            if b - a < n and a > 0:
                out[a:b] = out[a - 1]
    return out


def b7_out(d: pd.DataFrame) -> pd.Series:
    """The plain Go model's near-native trap: Q >= 0.6, b7-b11 and b9-b10 formed, b7-b10 not."""
    return (d.Q >= 0.6) & formed(d["q_b7-b11"]) & formed(d["q_b9-b10"]) & ~formed(d["q_b7-b10"])


def km_median(t: np.ndarray, event: np.ndarray) -> float:
    """Kaplan-Meier median; runs without the event are censored at their t."""
    o = np.lexsort((~event, t))
    s = 1.0
    for k, (ti, ei) in enumerate(zip(t[o], event[o])):
        if ei:
            s *= 1 - 1 / (len(t) - k)
            if s <= 0.5:
                return float(ti)
    return np.inf


def km_interval(t: np.ndarray, event: np.ndarray, nboot: int = 1000) -> tuple[float, float]:
    """95 % bootstrap interval (runs resampled) of the Kaplan-Meier median; inf = not reached by half the runs."""
    rng = np.random.default_rng(1)
    b = [km_median(t[i], event[i]) for i in (rng.integers(len(t), size=len(t)) for _ in range(nboot))]
    return tuple(float(x) for x in np.quantile(b, [0.025, 0.975], method="inverted_cdf"))


def tscan() -> None:
    rows = []
    for r in runs(("tscan",)):
        d = load(r)
        csv = pd.read_csv(P / (r["run"] + ".csv"))
        h = d.iloc[len(d) // 2:]
        unf = csv.time_tau[csv.Q < 0.2]
        row = dict(system=r["system"], model=r["model"], lam=r["lam"], T=r["T"], length_tau=csv.time_tau.iloc[-1],
                   t_unfold=unf.iloc[0] if len(unf) else np.nan, Q_lasthalf=h.Q.mean(),
                   E_nonnative_lasthalf=h.E_nonnative.mean() if "E_nonnative" in h else np.nan,
                   edge=h[[f"q_{k}" for k in EDGE]].values.mean(), core=h[[f"q_{k}" for k in CORE]].values.mean(),
                   m_b10_b11=h["m_b10-b11"].mean(), P_mis=(h["m_b10-b11"] >= MIS).mean(), b7_out=b7_out(h).mean())
        for k in NATIVE:
            row[f"q_{k}"] = h[f"q_{k}"].mean()
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(["system", "model", "T"])
    df.round(3).to_csv(OUT / "tscan_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(df[["system", "model", "T", "length_tau", "t_unfold", "Q_lasthalf", "edge", "core", "m_b10_b11",
                  "P_mis", "b7_out"]].round(2).to_string(index=False))


def fold() -> None:
    """Per folding run: time of first Q >= 0.75, of b7 inserted (on b10 and b11) and of the native state (b7 inserted,
    edge docked), time spent b10-b11 mispaired and half zipped before them, end state; then per system x model x T."""
    rows = []
    for r in runs(("fold",)):
        d = load(r)
        t = d.time_tau.values
        lab = cored(macro_labels(d), r["frame_tau"])
        nat = lab == MACROS.index("N")
        mis = d["m_b10-b11"].values >= MIS
        half = lab == MACROS.index("half")
        iN = int(np.argmax(nat)) if nat.any() else len(t)
        b7in = np.isin(lab, [MACROS.index("core"), MACROS.index("N")])
        iB = int(np.argmax(b7in)) if b7in.any() else len(t)
        meta = json.loads(suf(P / r["run"], ".json").read_text())
        done = suf(P / r["run"], "_done.txt").read_text()
        t_stop = float(re.search(r"time_tau ([\d.]+)", done).group(1))
        hold = meta.get("stop_hold", 0) * meta["report_every"] * meta["dt"]
        iQ = int(np.argmax(d.Q.values >= Q_FOLD)) if (d.Q.values >= Q_FOLD).any() else len(t)
        pre = slice(0, iN)
        rows.append(dict(run=r["run"], system=r["system"], model=r["model"], lam=r["lam"], variant=r["variant"],
                         T=r["T"], seed=r["seed"], length_tau=t[-1], t_Q75=t[iQ] if iQ < len(t) else np.nan,
                         t_N=t[iN] if iN < len(t) else np.nan, reached_N=iN < len(t),
                         t_b7in=t[iB] if iB < len(t) else np.nan, reached_b7in=iB < len(t),
                         t_mis_before_b7in=mis[:iB].sum() * r["frame_tau"],
                         mis_before_N=bool(mis[pre].any()), t_mis_before_N=mis[pre].sum() * r["frame_tau"],
                         share_mis_before_N=mis[pre].mean() if iN else 0.0,
                         P_mis_after_N=mis[iN:].mean() if iN < len(t) else np.nan,
                         b7_out_before_N=b7_out(d.iloc[pre]).sum() * r["frame_tau"],
                         t_half_before_b7in=half[:iB].sum() * r["frame_tau"], half_before_N=bool(half[pre].any()),
                         t_half_before_N=half[pre].sum() * r["frame_tau"],
                         end_state=MACROS[np.bincount(lab[t >= t[-1] - 1000], minlength=len(MACROS)).argmax()],
                         stop_native=bool(meta.get("stop_native")), reached_N_stop="native state" in done,
                         t_N_stop=t_stop - hold if "native state" in done else np.nan))
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.round(3).to_csv(OUT / "fold_runs.csv", index=False)
    out = []
    for (system, model, T), g in df.groupby(["system", "model", "T"]):
        row = dict(system=system, model=model, T=T, n_runs=len(g))
        for k in ("N", "b7in") + (("N_stop",) if g.stop_native.all() else ()):
            ev = g[f"reached_{k}"].values
            tt = np.where(ev, g[f"t_{k}"].values, g.length_tau.values)
            lo, hi = km_interval(tt, ev)
            row |= {f"reached_{k}": int(ev.sum()), f"median_t_{k}": km_median(tt, ev), f"median_t_{k}_lo": lo,
                    f"median_t_{k}_hi": hi}
        row |= dict(mean_t_mis_before_b7in=g.t_mis_before_b7in.mean(), runs_mis_before_N=int(g.mis_before_N.sum()),
                    mean_t_mis_before_N=g.t_mis_before_N.mean(), mean_share_mis_before_N=g.share_mis_before_N.mean(),
                    runs_half_before_N=int(g.half_before_N.sum()), mean_t_half_before_N=g.t_half_before_N.mean(),
                    end_states_not_N=" ".join(f"{a}:{b}" for a, b in g.end_state[~g.reached_N].value_counts().items()))
        out.append(row)
    s = pd.DataFrame(out)
    s.round(3).to_csv(OUT / "fold_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(s.round(2).to_string(index=False))


def episodes() -> None:
    """Episodes (maximal stretches of one cored macrostate) before the first N, T 1.05 runs: X episodes (count, median
    length, longest per run), where X and Xn episodes of >= 50 tau go next (Xn -> X = b7 pushed off b11 by b10;
    Xn -> half / core / N = on towards the native), and the Kaplan-Meier median from b7 in to N (edge docking)."""
    rows = []
    for r in runs(("fold",)):
        if abs(r["T"] - 1.05) > 1e-6:
            continue
        d = load(r)
        lab = cored(macro_labels(d), r["frame_tau"])
        t = d.time_tau.values
        isn = lab == MACROS.index("N")
        iN = int(np.argmax(isn)) if isn.any() else len(lab)
        e = np.flatnonzero(np.diff(lab[:iN])) + 1
        starts, ends = np.r_[0, e], np.r_[e, iN]
        for k, (a, b) in enumerate(zip(starts, ends)):
            nxt = MACROS[lab[b]] if b < len(lab) else "end"
            rows.append(dict(system=r["system"], model=r["model"], run=r["run"], state=MACROS[lab[a]],
                             length=(b - a) * r["frame_tau"], next=nxt))
    ep = pd.DataFrame(rows)
    fr = pd.read_csv(OUT / "fold_runs.csv")
    fr = fr[fr["T"].round(2) == 1.05]
    out = []
    for (system, model), g in ep.groupby(["system", "model"]):
        x, xn = g[g.state == "X"], g[g.state == "Xn"]
        lx, lxn = x[x.length >= 50], xn[xn.length >= 50]
        f = fr[(fr.system == system) & (fr.model == model) & fr.reached_b7in]
        ev = f.reached_N.values.astype(bool)
        dt = np.where(ev, f.t_N - f.t_b7in, f.length_tau - f.t_b7in)
        out.append(dict(system=system, model=model, X_episodes=len(x), X_median_tau=x.length.median(),
                        X_longest_per_run_median=x.groupby("run").length.max().median() if len(x) else 0,
                        X_ge50=len(lx), X_ge50_next=" ".join(f"{a}:{b}" for a, b in lx.next.value_counts().items()),
                        Xn_ge50=len(lxn), Xn_ge50_to_X=int((lxn.next == "X").sum()),
                        Xn_ge50_on=int(lxn.next.isin(["half", "core", "N"]).sum()),
                        Xn_ge50_next=" ".join(f"{a}:{b}" for a, b in lxn.next.value_counts().items()),
                        b7in_to_N_median=km_median(dt, ev), b7in_to_N_reached=f"{ev.sum()}/{len(ev)}"))
    s = pd.DataFrame(out)
    s.round(1).to_csv(OUT / "episodes.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        print(s.round(1).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["frames", "tscan", "fold", "episodes"])
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.step == "frames":
        with Pool(a.procs) as pool:
            for msg in pool.imap_unordered(frames, runs()):
                print(msg, flush=True)
    elif a.step == "tscan":
        tscan()
    elif a.step == "fold":
        fold()
    else:
        episodes()


if __name__ == "__main__":
    main()
