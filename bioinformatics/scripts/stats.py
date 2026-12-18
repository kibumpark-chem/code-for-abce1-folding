#!/usr/bin/env python3
"""Statistics of the MJ margin dE = e(β10–β11) − e(β7–β10) between Ctr86 groups.

Source: 13_genome_margin/scripts/stats.py of the lab project, copied unchanged except for the usage line and the
removal of the --figdata option, which wrote copies of these tables for the lab project's figure notebook.

Groups (prepare.py): archaea; eukaryotes with Ctr86; eukaryotes without Ctr86 (verified absent, BUSCO >= 90 %);
eukaryotes undetermined (left out). Sequences of related species are not independent, so every test is run on three
units, from least to most conservative: proteome (one ABCE1 per reference proteome), 90 % identity cluster (median of
its members) and genus (median of its proteomes).

Per contrast and unit: medians, Mann–Whitney U (two-sided), Hodges–Lehmann shift, and a 95 % hierarchical bootstrap
interval of the difference in medians that resamples taxonomic orders, then genera within orders (10,000 draws), so
the interval reflects how many independent lineages carry the signal rather than how many genomes were sequenced.
A linear mixed model (statsmodels MixedLM; random intercepts for phylum, with class and order as nested variance
components) gives the group effect with taxonomic non-independence modelled explicitly.

Robustness: the same contrast with the 5-residue windows of the original notebook, the composition-normalised margin,
the mean over all ABCE1 copies of a proteome, clusters at 70 and 50 %, and all 729 strand definitions (each strand end
moved by −1, 0 or +1).

Within eukaryotes, each lineage-wide Ctr86 loss (phylum in which >= 80 % of the reference proteomes with ABCE1 lack
Ctr86, over >= 3 genera) is compared with the Ctr86-containing members of the nearest larger clade that keeps Ctr86;
the signs over lineages give a test with independent losses as units.

Usage: python -I scripts/stats.py data [--boot 10000]
Outputs: out/margin_stats.tsv, out/margin_components.tsv, out/margin_robustness.tsv, out/margin_shift_contrasts.tsv,
out/margin_losses.tsv, out/margin_units.tsv, out/margin_summary.json, stdout summary.
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()
OUT = Path(a.root).resolve() / "out"
M = pd.read_csv(OUT / "margin_proteomes.tsv", sep="\t")
SH = np.load(OUT / "margin_shifts.npy")
M["row"] = np.arange(len(M))
M = M[M.group != "euk_undetermined"].copy()
CONTRASTS = [("archaea", "euk_ctr86"), ("euk_no_ctr86", "euk_ctr86"), ("archaea", "euk_no_ctr86")]
rng = np.random.default_rng(20261102)


def units(df: pd.DataFrame, col: str, unit: str) -> pd.DataFrame:
    if unit == "proteome":
        return df[["group", "phylum", "class", "order", "genus", col]].rename(columns={col: "v"})
    key = {"cluster90": "cluster90", "cluster70": "cluster70", "cluster50": "cluster50", "genus": "genus"}[unit]
    g = df.groupby(["group", key])
    out = g[col].median().rename("v").reset_index()
    tax = g[[c for c in ("phylum", "class", "order", "genus") if c != key]].first().reset_index()
    return out.merge(tax, on=["group", key])


def hl(x, y) -> float:
    return float(np.median(np.subtract.outer(x, y)))


def hboot(df_unit: pd.DataFrame, g1: str, g2: str, n: int) -> tuple[float, float]:
    """Difference of medians g1 − g2; resample orders, then units within each drawn order, per group."""
    def draw(sub):
        groups = [np.asarray(v) for _, v in sub.groupby("order").v]
        vals = np.concatenate(groups)
        size = np.array([len(g) for g in groups])
        off = np.r_[0, np.cumsum(size)[:-1]]
        out = np.empty(n)
        for b in range(n):
            pick = rng.integers(0, len(groups), size=len(groups))
            s = size[pick]
            idx = np.repeat(off[pick], s) + (rng.random(s.sum()) * np.repeat(s, s)).astype(int)
            out[b] = np.median(vals[idx])
        return out
    d = draw(df_unit[df_unit.group == g1]) - draw(df_unit[df_unit.group == g2])
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def contrast(df: pd.DataFrame, col: str, unit: str, g1: str, g2: str, boot: int) -> dict:
    u = units(df, col, unit)
    x, y = u[u.group == g1].v.values, u[u.group == g2].v.values
    lo, hi = hboot(u, g1, g2, boot) if boot else (np.nan, np.nan)
    return dict(metric=col, unit=unit, g1=g1, g2=g2, n1=len(x), n2=len(y),
                orders1=u[u.group == g1].order.nunique(), orders2=u[u.group == g2].order.nunique(),
                median1=float(np.median(x)), median2=float(np.median(y)), diff_median=float(np.median(x) - np.median(y)),
                hl_shift=hl(x, y), boot_lo=lo, boot_hi=hi, mw_p=float(mannwhitneyu(x, y).pvalue))


def mixed(df: pd.DataFrame, col: str, g1: str, g2: str) -> dict:
    import statsmodels.formula.api as smf
    d = df[df.group.isin([g1, g2])].copy()
    d["y"] = d[col]
    d["is_g1"] = (d.group == g1).astype(float)
    try:
        m = smf.mixedlm("y ~ is_g1", d, groups=d["phylum"],
                        vc_formula={"cls": "0 + C(Q('class'))", "ord": "0 + C(Q('order'))"}).fit(reml=True)
        ci = m.conf_int().loc["is_g1"].values
        return dict(mixed_coef=float(m.params["is_g1"]), mixed_lo=float(ci[0]), mixed_hi=float(ci[1]),
                    mixed_p=float(m.pvalues["is_g1"]), mixed_converged=bool(m.converged))
    except Exception as e:                                             # noqa: BLE001
        return dict(mixed_coef=np.nan, mixed_lo=np.nan, mixed_hi=np.nan, mixed_p=np.nan, mixed_converged=str(e)[:60])


# main table: dE at the three units, every contrast
rows = []
for g1, g2 in CONTRASTS:
    for unit in ("proteome", "cluster90", "genus"):
        r = contrast(M, "dE", unit, g1, g2, a.boot)
        if unit == "proteome":
            r.update(mixed(M, "dE", g1, g2))
        rows.append(r)
S = pd.DataFrame(rows)
S.to_csv(OUT / "margin_stats.tsv", sep="\t", index=False)

# components of the margin (which pairing differs)
comp = []
for col in ("e_nat", "e_nn", "e_7_11"):
    for g1, g2 in CONTRASTS:
        comp.append(contrast(M, col, "genus", g1, g2, 0))
pd.DataFrame(comp).to_csv(OUT / "margin_components.tsv", sep="\t", index=False)

# robustness
rob = []
for col in ("dE", "dE_win5_sum", "dE_norm", "dE_allcopies"):
    for unit in ("genus", "cluster90", "cluster70", "cluster50"):
        for g1, g2 in CONTRASTS:
            rob.append(contrast(M, col, unit, g1, g2, 0))
R = pd.DataFrame(rob)
sh_rows = []
for j in range(SH.shape[1]):
    M["_s"] = SH[M.row.values, j]
    for g1, g2 in CONTRASTS:
        c = contrast(M, "_s", "genus", g1, g2, 0)
        sh_rows.append(dict(shift=j, g1=g1, g2=g2, diff_median=c["diff_median"], mw_p=c["mw_p"]))
SHR = pd.DataFrame(sh_rows)
SHR.to_csv(OUT / "margin_shift_contrasts.tsv", sep="\t", index=False)
R.to_csv(OUT / "margin_robustness.tsv", sep="\t", index=False)

# within-eukaryote losses. A sporadic absence inside a Ctr86-containing genus is more likely a gap in the gene models
# than a loss, and its ABCE1 is nearly identical to its relatives', so it cannot test anything. A lineage-wide loss is a
# phylum in which >= 80 % of the reference proteomes with ABCE1 lack Ctr86, over >= 3 genera; all its Ctr86-free
# proteomes (any BUSCO) are compared with the Ctr86-containing members of the nearest larger clade that keeps Ctr86.
ALL = pd.read_csv(OUT / "margin_proteomes.tsv", sep="\t")
LIN = pd.read_csv(Path(a.root).resolve() / "raw" / "proteomes.tsv", sep="\t").set_index("Proteome Id")["Taxonomic lineage"]
ALL["lineage"] = ALL.proteome.map(LIN).fillna("")
EU = ALL[ALL.domain == "Eukaryota"].copy()
EU["absent"] = EU.group.isin(["euk_no_ctr86", "euk_undetermined"])
REFCLADE = {"Microsporidia": "Fungi", "Apicomplexa": "Alveolata", "Nematoda": "Ecdysozoa",
            "Platyhelminthes": "Spiralia", "Fornicata": "Metamonada", "Parabasalia": "Metamonada"}
ph = EU.groupby("phylum").agg(n=("proteome", "size"), genera=("genus", "nunique"), frac_absent=("absent", "mean"))
wide = ph[(ph.frac_absent >= 0.8) & (ph.genera >= 3)].index.tolist()
loss = []
for p_ in wide:
    sub = EU[(EU.phylum == p_) & EU.absent]
    clade = REFCLADE.get(p_)
    ref = EU[(EU.group == "euk_ctr86") & (EU.phylum != p_) & EU.lineage.str.contains(rf"\b{clade}\b")] if clade \
        else EU.iloc[:0]
    gl, gr = sub.groupby("genus").dE.median(), ref.groupby("genus").dE.median()
    loss.append(dict(lineage=p_, reference=f"{clade} with Ctr86" if clade else "none", n_absent_proteomes=len(sub),
                     n_absent_genera=len(gl), frac_absent=float(ph.frac_absent[p_]), n_ref_genera=len(gr),
                     median_absent=float(gl.median()), median_ref=float(gr.median()) if len(gr) else np.nan,
                     diff=float(gl.median() - gr.median()) if len(gr) else np.nan,
                     mw_p=float(mannwhitneyu(gl, gr).pvalue) if len(gl) > 1 and len(gr) > 1 else np.nan,
                     median_dE_norm_absent=float(sub.groupby("genus").dE_norm.median().median()),
                     median_dE_norm_ref=float(ref.groupby("genus").dE_norm.median().median()) if len(gr) else np.nan))
L = pd.DataFrame(loss)
L.to_csv(OUT / "margin_losses.tsv", sep="\t", index=False)
LL = L.dropna(subset=["diff"])
k = int((LL["diff"] > 0).sum())
sign_p = float(binomtest(k, len(LL), 0.5).pvalue) if len(LL) else np.nan

# shift summary
summ = {}
for g1, g2 in CONTRASTS:
    s = SHR[(SHR.g1 == g1) & (SHR.g2 == g2)]
    summ[f"{g1} vs {g2}"] = dict(share_positive=float((s.diff_median > 0).mean()),
                                 share_p_lt_0_05=float((s.mw_p < 0.05).mean()),
                                 diff_median_range=[float(s.diff_median.min()), float(s.diff_median.max())])
units_tab = M.groupby("group").agg(proteomes=("proteome", "size"), cluster90=("cluster90", "nunique"),
                                   genera=("genus", "nunique"), orders=("order", "nunique"),
                                   phyla=("phylum", "nunique"))
units_tab.to_csv(OUT / "margin_units.tsv", sep="\t")
json.dump(dict(shift_summary=summ, losses_positive=k, losses_n=len(L), losses_sign_p=sign_p),
          open(OUT / "margin_summary.json", "w"), indent=1)
pd.set_option("display.width", 220)
print(units_tab.to_string())
print(S[["unit", "g1", "g2", "n1", "n2", "median1", "median2", "diff_median", "hl_shift", "boot_lo", "boot_hi",
         "mw_p", "mixed_coef", "mixed_lo", "mixed_hi", "mixed_p"]].round(4).to_string(index=False))
print(pd.DataFrame(comp)[["metric", "g1", "g2", "median1", "median2", "diff_median", "mw_p"]].round(4).to_string(index=False))
print(json.dumps(summ, indent=1))
print(L.round(4).to_string(index=False))
print("lineage-wide losses with a higher margin than their Ctr86 relatives:", k, "of", len(LL), "sign test P", sign_p)
