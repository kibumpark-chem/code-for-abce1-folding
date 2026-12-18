#!/usr/bin/env python3
"""The numbers of the folding simulations quoted in the text, recomputed from the processed results in results/ and
the native structures in inputs/. Prints them and writes results/paper_numbers.json. (The genome-wide margin:
bioinformatics/scripts/stats.py.)

Source: the number parts of the lab project's figure scripts (manuscript/figures/publication/scripts/extract_data.py and
extract_s7_model_data.py: logrank, km_median, native_sep_medians, separations, smog_runs, half_dwell, pairing_order,
lambda0_runs) and the number cells of its figure notebooks (the printed lines). Copied unchanged except for the paths,
the removal of the tables that only the figures plot, the helpers p_text, CONDS and COND_SHORT taken from its
figlib.py, one key renamed ("pairing order"), the figure labels of the printout replaced by what each line reports,
and two additions: the printout of the log-rank P values of the hold comparisons (already in
paper_numbers.json), and register_pairs() for the frame counts and shares of the β7–β10 register pairs.

Inputs
    inputs/strand_pairings.csv, inputs/smog2/{sce,pab}_nbd1_CA.xml, *_nbd1.adj.pdb   strands, native contacts, DSSP
    results/fold_runs.csv                 hydrophobic model (H100) runs, no hold, and model without non-native
                                          attraction (L000) runs (analyze_strands.py)
    results/{hold_runs,nohold_runs,hold_compare,hold_routes}.csv   hold and controls (hold_compare.py)
    results/pairing_order_runs.csv        when each pairing forms (pairing_order.py)
    results/register_pairs.csv            β7–β10 register and latch contacts (register_pairs.py)

Usage (from the simulations folder): python scripts/paper_numbers.py
"""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, fisher_exact, mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, ROOT  # noqa: E402

S = ROOT
R = RESULTS
FIRST = 78                                            # bead 1 = residue 78 (Rli1 and PaABCE1 NBD1 models)
CAP = 4e4                                             # τ, end of every hydrophobic-model folding run
NUM: dict = {}
CONDS = ["no hold", "hold", "timed", "a10 hold"]
COND_SHORT = {"no hold": "no hold", "hold": "hairpin hold", "timed": "timed release", "a10 hold": "α10 hold"}


def logrank(t1, e1, t2, e2) -> float:
    """Two-sample log-rank test (chi-square, 1 df)."""
    t, e = np.r_[t1, t2].astype(float), np.r_[e1, e2].astype(bool)
    g = np.r_[np.zeros(len(t1)), np.ones(len(t2))]
    o = ex = v = 0.0
    for u in np.unique(t[e]):
        at = t >= u
        n, n1 = at.sum(), (at & (g == 0)).sum()
        d, d1 = ((t == u) & e).sum(), ((t == u) & e & (g == 0)).sum()
        o += d1
        ex += d * n1 / n
        v += d * (n1 / n) * (1 - n1 / n) * (n - d) / max(n - 1, 1)
    return float(chi2.sf((o - ex) ** 2 / v, 1)) if v > 0 else 1.0


def km_median(t, e) -> float:
    t, e = np.asarray(t, float), np.asarray(e, bool)
    s = 1.0
    for u in np.unique(t[e]):
        n, d = (t >= u).sum(), ((t == u) & e).sum()
        s *= 1 - d / n
        if s <= 0.5:
            return float(u)
    return float("inf")


def p_text(p: float, prefix: str = "P = ") -> str:
    """P value with two significant digits; below 0.001 as m × 10^e (mathtext superscript)."""
    if p >= 0.001:
        return f"{prefix}{p:.2f}" if p >= 0.1 else f"{prefix}{p:.2g}"
    e = int(np.floor(np.log10(p)))
    m = f"{p / 10 ** e:.1f}"
    if m == "10.0":
        m, e = "1.0", e + 1
    m = m[:-2] if m.endswith(".0") else m
    return f"{prefix}{m} × 10$^{{{e}}}$"


# -------------------------------------------------------------------------------------- strand separations

def elements() -> pd.DataFrame:
    """Native DSSP strands and helices (scripts/common.py), manuscript names (NBD1-local + 4)."""
    from common import elements as dssp
    rows = []
    for s in ("sce", "pab"):
        for n, a, b in dssp(s):
            rows.append(dict(system=s, name=f"{'β' if n[0] == 'b' else 'α'}{int(n[1:]) + 4}",
                             kind="strand" if n[0] == "b" else "helix", start=a + FIRST, end=b + FIRST))
    return pd.DataFrame(rows)


def native_sep_medians(system: str) -> dict[str, float]:
    """Median j - i of the native contacts between two strands (strand ranges of inputs/strand_pairings.csv; native
    contacts of the 10-12 model, the same 722 / 690 pairs as the Gaussian model); contact_order.py of the lab project."""
    st = {}
    for txt in pd.read_csv(S / "inputs" / "strand_pairings.csv").query("system == @system").strands:
        for m in re.finditer(r"(b\d) (\d+)-(\d+)", txt):
            st[m.group(1)] = (int(m.group(2)) - FIRST, int(m.group(3)) - FIRST)
    lab = lambda i: next((k for k, (lo, hi) in st.items() if lo <= i <= hi), "")  # noqa: E731
    seps: dict[str, list[int]] = {}
    for ct in ET.parse(S / "inputs" / "smog2" / f"{system}_nbd1_CA.xml").getroot().iter("contacts_type"):
        for it in ct.iter("interaction"):
            i, j = int(it.attrib["i"]) - 1, int(it.attrib["j"]) - 1
            si, sj = lab(i), lab(j)
            if si and sj and si != sj:
                seps.setdefault("-".join(sorted([si, sj])), []).append(j - i)
    return {k: float(np.median(v)) for k, v in seps.items()}


def separations(el: pd.DataFrame) -> pd.DataFrame:
    """Sequence separation between strands: closest and farthest residue pair from the strand ranges, and (native
    pairings) the median |i - j| of their native contacts."""
    rows = []
    for s in ("sce", "pab"):
        co = native_sep_medians(s)
        e = el[(el.system == s) & (el.kind == "strand")].set_index("name")
        for a, b, key, native in (("β7", "β10", "b3-b6", True), ("β7", "β11", "b3-b7", True),
                                  ("β10", "β11", None, False)):
            lo = int(e.loc[b, "start"] - e.loc[a, "end"])
            hi = int(e.loc[b, "end"] - e.loc[a, "start"])
            med = co[key] if key else np.nan
            rows.append(dict(system=s, pair=f"{a}–{b}", native=native, sep_min=lo, sep_max=hi,
                             sep_median_native_contacts=med))
    d = pd.DataFrame(rows)
    NUM["separations"] = {f"{r.system} {r.pair}": [r.sep_min, r.sep_max, r.sep_median_native_contacts]
                          for r in d.itertuples()}
    return d


# ---------------------------------------------------------------------------------------- folding runs

def smog_runs() -> pd.DataFrame:
    """One row per hydrophobic-model folding run of Rli1 and PaABCE1: no hold (nohold_runs.csv, the hydrophobic runs)
    and the three held conditions (hold_runs.csv)."""
    h = pd.read_csv(R / "hold_runs.csv")
    o = pd.read_csv(R / "nohold_runs.csv",
                    dtype={"b7b10_at_release": object})   # empty here; object as in the orthologue table, so that
    #                                                       the held rows keep True / False after the concat
    nh = o[(o.cond == "no hold") & o.system.isin(["sce", "pab"])]
    pair = h.drop_duplicates(["system", "key"]).set_index(["system", "key"])
    same = nh.set_index(["system", "key"]).loc[pair.index]
    assert len(pair) == 60 and (same.folded.values == pair.no_hold_folded.values).all()
    assert np.allclose(same.t.values, pair.no_hold_t.values)
    cols = ["system", "cond", "key", "folded", "t", "route", "end_state", "t_Xn_half_before_N", "t_release",
            "b7b10_at_release", "t_Xn_half_after_release", "t_release_to_N_stop", "run"]
    df = pd.concat([nh, h], ignore_index=True)[cols]
    df["folded"] = df.folded.astype(bool)
    assert (df.loc[~df.folded, "t"] == CAP).all(), "every run that did not fold ran to the cap"
    cmp_ = pd.read_csv(R / "hold_compare.csv").set_index(["system", "cond"])
    for (s, c), g in df.groupby(["system", "cond"]):
        assert cmp_.folded[s, c] == f"{g.folded.sum()}/{len(g)}", (s, c)
    rt = pd.read_csv(R / "hold_routes.csv")
    got = df.groupby(["system", "cond", "route"]).agg(runs=("folded", "size"), folded=("folded", "sum")).reset_index()
    m = rt.merge(got, on=["system", "cond", "route"], suffixes=("", "_runs"))
    assert len(m) == len(rt) and (m.runs == m.runs_runs).all() and (m.folded == m.folded_runs).all()
    # numbers quoted in the text
    num = {}
    for c in ("no hold", "hold", "timed", "a10 hold"):
        for s in ("sce", "pab"):
            g = df[(df.system == s) & (df.cond == c)]
            num[f"{s} {c} folded"] = f"{int(g.folded.sum())}/{len(g)}"
            num[f"{s} {c} median"] = km_median(g.t, g.folded)
    a, b = df[(df.system == "sce") & (df.cond == "no hold")], df[(df.system == "pab") & (df.cond == "no hold")]
    num["no hold Rli1 vs Pa log-rank"] = logrank(a.t, a.folded, b.t, b.folded)
    num["no hold Rli1 vs Pa Fisher"] = fisher_exact([[a.folded.sum(), (~a.folded).sum()],
                                                     [b.folded.sum(), (~b.folded).sum()]]).pvalue
    num["no hold end states"] = {f"{s} {k}": int(v) for (s, k), v in
                                 df[df.cond == "no hold"].groupby(["system", "end_state"]).size().items()}
    nf = (~a.folded).sum()
    num["Fisher: Rli1 failing runs (all, β7 on β11 at the end) vs 0 of 30"] = fisher_exact([[nf, 30 - nf], [0, 30]]).pvalue
    nh_ = (a.end_state[~a.folded] == "half").sum()
    num["Fisher: Rli1 runs ending half zipped vs 0 of 30"] = fisher_exact([[nh_, 30 - nh_], [0, 30]]).pvalue
    for s in ("sce", "pab"):
        g0 = df[(df.system == s) & (df.cond == "no hold")]
        g1 = df[(df.system == s) & (df.cond == "hold")]
        num[f"{s} hold vs no hold Fisher"] = fisher_exact([[g1.folded.sum(), (~g1.folded).sum()],
                                                          [g0.folded.sum(), (~g0.folded).sum()]]).pvalue
        num[f"{s} hold vs no hold log-rank"] = logrank(g1.t, g1.folded, g0.t, g0.folded)
        r = g1.t_release
        num[f"{s} hold release median"] = float(np.median(r))
    for c in ("a10 hold", "timed"):
        g = df[(df.system == "sce") & (df.cond == c)]
        g1 = df[(df.system == "sce") & (df.cond == "hold")]
        num[f"sce {c} vs hold Fisher"] = fisher_exact([[g.folded.sum(), (~g.folded).sum()],
                                                      [g1.folded.sum(), (~g1.folded).sum()]]).pvalue
        num[f"sce {c} vs hold log-rank"] = logrank(g.t, g.folded, g1.t, g1.folded)
    rows = df.groupby(["system", "cond", "route"]).agg(runs=("folded", "size"), folded=("folded", "sum"))
    num["routes"] = {f"{s} {c} {r}": f"{int(v.folded)}/{int(v.runs)}" for (s, c, r), v in rows.iterrows()}
    rs = lambda s, c: rows.loc[(s, c)]  # noqa: E731
    b11 = [[int(rs(s, "no hold").runs.get("b11 first", 0)), int(rs(s, "no hold").runs.get("b10 first", 0))]
           for s in ("sce", "pab")]
    num["β7 on β11 first (of runs with either first), Rli1 vs Pa, Fisher"] = fisher_exact(b11).pvalue
    fo = [[int(rs(s, "no hold").folded["b11 first"]),
           int(rs(s, "no hold").runs["b11 first"] - rs(s, "no hold").folded["b11 first"])] for s in ("sce", "pab")]
    num["folded after β11 first, Rli1 vs Pa, Fisher"] = fisher_exact(fo).pvalue
    t = df[df.cond == "timed"]
    num["timed split"] = {f"{s} b7b10 at release={k}": dict(runs=int(len(g)), folded=int(g.folded.sum()),
                                                             Xn_half_after=int((g.t_Xn_half_after_release > 0).sum()))
                          for (s, k), g in t.groupby(["system", "b7b10_at_release"])}
    NUM["smog_hydrophobic"] = num
    return df


def half_dwell() -> None:
    """Time in the half-zipped state before the native state (fold_runs.csv, cored labels), hydrophobic model."""
    f = pd.read_csv(R / "fold_runs.csv")
    g = f[(f.model == "H100") & np.isclose(f["T"], 1.05)][["system", "seed", "reached_N", "t_half_before_N",
                                                           "half_before_N", "end_state"]]
    a, b = g[g.system == "sce"].t_half_before_N, g[g.system == "pab"].t_half_before_N
    NUM["half dwell"] = dict(sce_mean_all_runs=float(a.mean()), pab_mean_all_runs=float(b.mean()),
                             sce_runs=int((a > 0).sum()), pab_runs=int((b > 0).sum()),
                             mannwhitney_all_runs=float(mannwhitneyu(a, b).pvalue),
                             mannwhitney_visiting_runs=float(mannwhitneyu(a[a > 0], b[b > 0]).pvalue))


def pairing_order() -> None:
    """When each native strand pairing forms per folding run (first frame from which it stays formed for
    50 τ: time, Q, time relative to folding), λ 0 (no non-native attraction) and the hydrophobic model (H100), T 1.05,
    30 runs each; made by scripts/pairing_order.py (pairing names there are already manuscript numbering)."""
    src = R
    r = pd.read_csv(src / "pairing_order_runs.csv")
    num = {}
    for (m, s), g in r.groupby(["model", "system"]):
        q = g.pivot(index="run", columns="pairing", values="Q_form")
        dt = g.pivot(index="run", columns="pairing", values="dt")
        t = g.pivot(index="run", columns="pairing", values="t_form").dropna(subset=["b7-b10", "b9-b10"])
        num[f"{m} {s}"] = dict(median_Q_form={k: round(float(q[k].median()), 3) for k in q.columns},
                               n_formed={k: int(q[k].notna().sum()) for k in q.columns},
                               median_dt_before_folding={k: float(dt[k].median()) for k in dt.columns},
                               n_folded=int(dt["b9-b10"].notna().sum()),
                               b7b10_after_b9b10=[int((t["b7-b10"] > t["b9-b10"]).sum()), len(t)])
    NUM["pairing order"] = num


def lambda0_runs() -> pd.DataFrame:
    """Folding runs of the model without non-native attraction (L000, T 1.05, 30 per protein): t = time of
    the stable native state (stop rule), or the run length for runs that never reached it (extract_s7_model_data.py)."""
    r = pd.read_csv(R / "fold_runs.csv")
    r = r[r.model == "L000"].copy()
    r["folded"] = r.reached_N_stop.astype(bool)
    r["t"] = r.t_N_stop.where(r.folded, r.length_tau)
    return r[["system", "model", "T", "seed", "folded", "t", "end_state"]]


def register_pairs() -> pd.DataFrame:
    """Share of the half-zipped and of the native Rli1 frames with each β7–β10 register pair or
    non-native latch contact formed (register_pairs.py, which needs the trajectories)."""
    r = pd.read_csv(R / "register_pairs.csv")
    NUM["register pairs"] = {
        st: dict(frames=int(g.frames.iloc[0]),
                 share={f"{k} {i}-{j}": float(v) for k, i, j, v in zip(g.kind_pair, g.res_i, g.res_j, g.share)})
        for st, g in r.groupby("state", sort=False)}
    return r


def main() -> None:
    SEP = separations(elements())
    RUNS = smog_runs()
    half_dwell()
    pairing_order()
    l0 = lambda0_runs()
    rp = register_pairs()

    # no hold, hairpin hold and the controls
    g = RUNS

    def frac(s, c):
        r = g[(g.system == s) & (g.cond == c)]
        return f"{int(r.folded.sum())}/{len(r)}"
    print("strand separations, residues apart (closest–farthest pair; median of the native contacts):")
    for r in SEP.itertuples():
        print(f"      {r.system} {r.pair}: {r.sep_min}–{r.sep_max}   median {r.sep_median_native_contacts}")
    a, b = g[(g.system == "sce") & (g.cond == "no hold")], g[(g.system == "pab") & (g.cond == "no hold")]
    print("no hold, folded: Rli1", frac("sce", "no hold"), " PaABCE1", frac("pab", "no hold"),
          "| log-rank", p_text(logrank(a.t, a.folded, b.t, b.folded)).replace("$", ""),
          "| medians", NUM["smog_hydrophobic"]["sce no hold median"], NUM["smog_hydrophobic"]["pab no hold median"], "τ")
    st = np.where(a.folded, "N", a.end_state)
    hz = NUM["smog_hydrophobic"]
    print("no hold, Rli1 end states:", {e: int((st == e).sum()) for e in ("N", "half", "Xn")},
          "| Fisher, 11 failures vs 0:", f"{hz['Fisher: Rli1 failing runs (all, β7 on β11 at the end) vs 0 of 30']:.1e}",
          "| 7 half zipped vs 0:", f"{hz['Fisher: Rli1 runs ending half zipped vs 0 of 30']:.3f}")
    for c in CONDS:
        print(f"{COND_SHORT[c]:13s} folded: Rli1 {frac('sce', c)}  PaABCE1 {frac('pab', c)}")
    print("first partner of β7 (folded/runs):", hz["routes"])
    print("hairpin hold vs no hold, Fisher: Rli1", f"{hz['sce hold vs no hold Fisher']:.1e}", " PaABCE1",
          f"{hz['pab hold vs no hold Fisher']:.2f}", "| release median Rli1/Pa", hz["sce hold release median"],
          hz["pab hold release median"])
    print("hairpin hold vs no hold, log-rank: Rli1", f"{hz['sce hold vs no hold log-rank']:.1e}", " PaABCE1",
          f"{hz['pab hold vs no hold log-rank']:.2f}")
    print("Rli1 controls against the hairpin hold, log-rank: α10 hold", f"{hz['sce a10 hold vs hold log-rank']:.1e}",
          " timed release", f"{hz['sce timed vs hold log-rank']:.3f}")

    # λ 0, register pairs, half-zipped dwell, timed release
    for s in ("sce", "pab"):
        g = l0[l0.system == s]
        print(f"λ0 {s}: folded {int(g.folded.sum())}/{len(g)}, half-zipped ends {(g.end_state == 'half').sum()}")
    ev = {s: (l0[l0.system == s].t.values.astype(float), l0[l0.system == s].folded.values.astype(bool))
          for s in ("sce", "pab")}
    print("λ0 log-rank P:", logrank(*ev["sce"], *ev["pab"]))
    h1 = RUNS[RUNS.cond == "no hold"]
    ev = {s: (h1[h1.system == s].t.values.astype(float), h1[h1.system == s].folded.values.astype(bool))
          for s in ("sce", "pab")}
    print("λ1 hydrophobic: folded", {s: int(ev[s][1].sum()) for s in ev}, "log-rank P:", logrank(*ev["sce"], *ev["pab"]))
    for st, g in rp.groupby("state", sort=False):
        print(f"register pairs, {'half-zipped' if st == 'half' else 'native'} Rli1 frames, n = {g.frames.iloc[0]}:",
              " | ".join(f"{k} " + ", ".join(f"{i}–{j} {v:.2f}" for i, j, v in zip(h.res_i, h.res_j, h.share))
                         for k, h in g.groupby("kind_pair", sort=False)))
    print("half-zipped dwell:", NUM["half dwell"])
    print("timed release split:", NUM["smog_hydrophobic"]["timed split"])
    fh = RUNS.groupby(["system", "cond"]).folded.sum().unstack()
    print("folded of 30:\n", fh.to_string())

    (R / "paper_numbers.json").write_text(json.dumps(NUM, indent=1, default=float, ensure_ascii=False))


if __name__ == "__main__":
    main()
