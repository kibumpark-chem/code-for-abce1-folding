#!/usr/bin/env python3
"""Per-proteome ABCE1 sequence, Ctr86 status and MJ margin between the native β7–β10 and the non-native β10–β11
pairing. Inputs in <root>/raw (fetch.py, verify_ctr86.py output in <root>/out); outputs in <root>/out.

Source: 13_genome_margin/scripts/prepare.py of the lab project, copied unchanged except for the paths of MAFFT and
MMseqs2 (PATH or the MAFFT / MMSEQS environment variables) and the usage line.

Steps
 1. Proteomes: UniProt reference proteomes of Eukaryota and Archaea; ranks (phylum … genus) from the NCBI taxonomy.
 2. Ctr86 status per proteome
      archaea                      no IPR051374 protein in any archaeal proteome
      eukaryote, present           >= 1 IPR051374 protein, or a Ctr86 confirmed by verify_ctr86.py (reciprocal search)
      eukaryote, absent            no IPR051374 protein, BUSCO complete >= 90 %, nothing confirmed by verify_ctr86.py
      eukaryote, undetermined      no IPR051374 protein and BUSCO < 90 % (or none): left out of every Ctr86 comparison
 3. Sequences: every IPR013283 (RLI1/ABCE1) entry of those proteomes that is not flagged as a fragment and is 500–700
    residues long. Seed alignment (MAFFT L-INS-i) of the Swiss-Prot entries, PaABCE1, SsoABCE1 and one sequence per
    phylum; every other candidate added to it with
    `mafft --add --keeplength --mapout`, so columns stay in seed coordinates and Rli1 numbering is exact.
 4. QC per sequence: no gap at the aligned columns of β7 (Rli1 105–110), β10 (273–277) and β11 (290–297) ± 2 residues,
    and no residue that MAFFT had to delete (an insertion relative to the seed) inside those windows; identity to Rli1
    over the NBD1 columns (78–307) >= 25 % (homologous alignment).
 5. One sequence per proteome: Swiss-Prot entry if any, else the QC-passed copy with the highest identity to Rli1 over
    NBD1 (paralogs and redundant entries collapse; the all-copies mean is kept for a sensitivity check).
 6. Energies (MJ, MIYS960101, RT units; the table of the simulations):
      e_nat = mean e over all residue pairs β7 × β10, e_nn = mean e over all pairs β10 × β11,
      dE = e_nn − e_nat  (> 0: the native β7–β10 pairing is the more favourable; register-free, as the non-native wells
      of the structure-based model and the 11_orthologs margin).
    Variants: the 5-residue windows of p18.1 mj_potential_and_beta_strands.ipynb (β7 105–109, β10 273–277, β11
    291–295); dE / |mean e over all NBD1 residue pairs| (composition-normalised); and all 729 strand definitions with
    each strand end moved by −1, 0 or +1.
 7. Redundancy: MMseqs2 clusters of the selected sequences within each group at 90, 70 and 50 % identity (coverage 80 %).

Outputs: out/margin_candidates.tsv (every candidate with QC), out/margin_proteomes.tsv (one row per proteome),
out/margin_shifts.npy (+ _index.tsv), out/alignment/*.

Usage: python -I scripts/prepare.py data ../simulations/inputs/aaindex3_MIYS960101.txt [--threads 12]
(MAFFT runs only if out/alignment/seed.aln.fasta and all.aln.fasta are missing; MMseqs2 always runs)
"""

import argparse
import itertools
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("aaindex3")
ap.add_argument("--threads", type=int, default=12)
a = ap.parse_args()
ROOT = Path(a.root).resolve()
RAW, OUT = ROOT / "raw", ROOT / "out"
ALN = OUT / "alignment"
ALN.mkdir(parents=True, exist_ok=True)
MAFFT, MMSEQS = os.environ.get("MAFFT", "mafft"), os.environ.get("MMSEQS", "mmseqs")   # on PATH, or full paths
REF = "Q03195"                                  # RLI1_YEAST
STRANDS = {"b7": (105, 110), "b10": (273, 277), "b11": (290, 297)}    # Rli1 DSSP (AlphaFold model), ABCE1 numbering
WIN5 = {"b7": (105, 109), "b10": (273, 277), "b11": (291, 295)}       # p18.1 notebook windows (0-based 104-108 ...)
FLANK = 2
NBD1 = (78, 307)
RANKS = ["domain", "kingdom", "phylum", "class", "order", "family", "genus"]


def ups(s):
    return re.findall(r"(UP\d+)", str(s))


# ------------------------------------------------------------------------------------------------- MJ table
def mj_table(path: str, entry: str = "MIYS960101") -> dict:
    lines = Path(path).read_text().splitlines()
    k = lines.index(f"H {entry}")
    m = next(i for i in range(k, len(lines)) if lines[i].startswith("M "))
    order = "ARNDCQEGHILKMFPSTWYV"
    t = {}
    for r, line in enumerate(lines[m + 1:m + 21]):
        for c, v in enumerate(line.split()):
            t[order[r], order[c]] = t[order[c], order[r]] = float(v)
    return t


MJ = mj_table(a.aaindex3)

# ----------------------------------------------------------------------------------------------- taxonomy
TAX = RAW / "taxdump"
parent, rank = {}, {}
with open(TAX / "nodes.dmp") as f:
    for line in f:
        p = line.split("\t|\t")
        parent[int(p[0])], rank[int(p[0])] = int(p[1]), p[2]
merged = {}
with open(TAX / "merged.dmp") as f:
    for line in f:
        p = line.split("\t|\t")
        merged[int(p[0])] = int(p[1].split("\t")[0])
name = {}
with open(TAX / "names.dmp") as f:
    for line in f:
        p = line.split("\t|\t")
        if p[3].startswith("scientific name"):
            name[int(p[0])] = p[1]


def ranks_of(taxid: int) -> dict:
    t = merged.get(taxid, taxid)
    out, path = {}, []
    while t in parent and t != 1:
        path.append(t)
        r = rank[t]
        r = "domain" if r in ("superkingdom", "domain") else r
        if r in RANKS and r not in out:
            out[r] = name.get(t, str(t))
        t = parent[t]
    # fill missing ranks with the nearest named ancestor so that groupings stay nested
    last = out.get("domain", "?")
    for r in RANKS:
        if r not in out:
            out[r] = f"{last} [no {r}]"
        last = out[r]
    return out


# ---------------------------------------------------------------------------------------------- proteomes
P = pd.read_csv(RAW / "proteomes.tsv", sep="\t").rename(columns={"Proteome Id": "proteome", "Organism": "organism",
                                                                 "Organism Id": "taxid", "BUSCO": "busco"})
P["busco_C"] = P.busco.str.extract(r"C:([\d.]+)%").astype(float)
R = pd.DataFrame([ranks_of(int(t)) for t in P.taxid])
P = pd.concat([P[["proteome", "organism", "taxid", "busco", "busco_C", "CPD", "Protein count"]], R], axis=1)
A = pd.read_csv(RAW / "abce1.tsv", sep="\t")
C = pd.read_csv(RAW / "ctr86.tsv", sep="\t")
A["proteome"] = A.Proteomes.map(ups)
A = A.explode("proteome").dropna(subset=["proteome"])
ctr = C.Proteomes.map(ups).explode().value_counts()
P["n_ctr86_interpro"] = P.proteome.map(ctr).fillna(0).astype(int)
ver = pd.read_csv(OUT / "ctr86_verification.tsv", sep="\t").set_index("proteome")
P["ctr86_confirmed_by_search"] = P.proteome.map(ver.confirmed_ctr86).fillna(-1).astype(int)   # -1: not searched


def status(r) -> str:
    if r.domain == "Archaea":
        return "archaea"
    if r.n_ctr86_interpro > 0 or r.ctr86_confirmed_by_search > 0:
        return "euk_ctr86"
    if r.busco_C >= 90 and r.ctr86_confirmed_by_search == 0:
        return "euk_no_ctr86"
    return "euk_undetermined"


P["group"] = P.apply(status, axis=1)
P = P[P.domain.isin(["Eukaryota", "Archaea"])]

# ------------------------------------------------------------------------------------------ candidates, MSA
cand = A[A.proteome.isin(P.proteome) & A.Fragment.isna() & A.Length.between(500, 700)].drop_duplicates("Entry")
cand = cand[cand.Sequence.str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+")]
# seed: Swiss-Prot entries, the two archaeal structures of the simulations, and one sequence per phylum (length
# closest to 600) so that every lineage has a close profile member when the rest is added
cand = cand.merge(P[["proteome", "phylum"]], on="proteome")
per_phylum = (cand.assign(d=(cand.Length - 600).abs()).sort_values(["phylum", "d", "Entry"])
              .drop_duplicates("phylum").Entry)
seed = cand[(cand.Reviewed == "reviewed") | cand.Entry.isin(["Q9UZA4", "Q980K5"]) | cand.Entry.isin(per_phylum)]
assert REF in set(seed.Entry)
seed_fa, add_fa = ALN / "seed.fasta", ALN / "add.fasta"
seed_fa.write_text("".join(f">{r.Entry}\n{r.Sequence}\n" for r in seed.itertuples()))
add = cand[~cand.Entry.isin(seed.Entry)]
add_fa.write_text("".join(f">{r.Entry}\n{r.Sequence}\n" for r in add.itertuples()))
seed_aln = ALN / "seed.aln.fasta"
if not seed_aln.exists():
    with open(seed_aln, "w") as fo:
        subprocess.run([str(MAFFT), "--localpair", "--maxiterate", "1000", "--thread", str(a.threads), "--quiet",
                        str(seed_fa)], stdout=fo, check=True)
full_aln = ALN / "all.aln.fasta"
if not full_aln.exists():
    with open(full_aln, "w") as fo:
        subprocess.run([str(MAFFT), "--add", str(add_fa), "--keeplength", "--mapout", "--thread", str(a.threads),
                        "--quiet", str(seed_aln)], stdout=fo, check=True)


def read_fasta(path: Path) -> dict:
    seqs, k = {}, None
    for line in open(path):
        line = line.rstrip()
        if line.startswith(">"):
            k = line[1:].split()[0]
            seqs[k] = []
        elif k:
            seqs[k].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


aln = read_fasta(full_aln)
ref_row = aln[REF]
col_of = {}                                    # Rli1 residue number -> alignment column
n = 0
for c, ch in enumerate(ref_row):
    if ch != "-":
        n += 1
        col_of[n] = c
assert "".join(ref_row[col_of[i]] for i in range(105, 111)) == "VLGLVG"
assert "".join(ref_row[col_of[i]] for i in range(273, 278)) == "YVICV"
assert "".join(ref_row[col_of[i]] for i in range(290, 298)) == "FVCIIYGV"

# residues MAFFT deleted (insertions relative to the seed), from the .map file next to add.fasta
deleted = {}
mp = Path(str(add_fa) + ".map")
k = None
for line in open(mp):
    if line.startswith(">"):
        k = line[1:].split()[0]
        deleted[k] = []
        continue
    if line.startswith("#"):
        continue
    p = [x.strip() for x in line.split(",")]
    if len(p) == 3 and p[2] == "-":
        deleted[k].append(int(p[1]))           # position in the original sequence


def seqpos(row: str, col: int) -> int:
    """1-based residue number in the sequence of the residue at alignment column col (it must be a residue)."""
    return len(row[:col + 1].replace("-", ""))


rows = []
nbd_cols = [col_of[i] for i in range(NBD1[0], NBD1[1] + 1)]
for e, row in aln.items():
    if e not in set(cand.Entry):
        continue
    qc = []
    for s, (lo, hi) in STRANDS.items():
        cols = [col_of[i] for i in range(lo - FLANK, hi + FLANK + 1)]
        if any(row[c] == "-" for c in cols):
            qc.append(f"gap in {s}")
            continue
        p0, p1 = seqpos(row, cols[0]), seqpos(row, cols[-1])
        if any(p0 < d < p1 for d in deleted.get(e, [])):
            qc.append(f"insertion in {s}")
    pairs = [(row[c], ref_row[c]) for c in nbd_cols if row[c] != "-"]
    ident = sum(x == y for x, y in pairs) / len(nbd_cols)
    if ident < 0.25:
        qc.append("NBD1 identity < 25 %")
    rows.append(dict(entry=e, ident_rli1_nbd1=round(ident, 4), qc="ok" if not qc else "; ".join(qc),
                     **{f"seq_{s}": "".join(row[col_of[i]] for i in range(lo - FLANK, hi + FLANK + 1))
                        for s, (lo, hi) in STRANDS.items()},
                     nbd1="".join(row[c] for c in nbd_cols)))
Q = pd.DataFrame(rows)
Q = Q.merge(cand[["Entry", "Reviewed", "Entry Name", "Organism", "Length", "proteome"]].rename(
    columns={"Entry": "entry", "Reviewed": "reviewed", "Entry Name": "entry_name", "Organism": "organism_name",
             "Length": "length"}), on="entry")


# ------------------------------------------------------------------------------------------------ energies
def mean_e(x: str, y: str) -> float:
    return float(np.mean([MJ[i, j] for i in x for j in y]))


def strand(seqwin: str, s: str, lo: int, hi: int) -> str:
    """Residues lo..hi (Rli1 numbering) from the stored window of strand s (window = STRANDS[s] ± FLANK)."""
    w0 = STRANDS[s][0] - FLANK
    return seqwin[lo - w0:hi - w0 + 1]


def energies(r) -> dict:
    st = {s: strand(r[f"seq_{s}"], s, *STRANDS[s]) for s in STRANDS}
    w5 = {s: strand(r[f"seq_{s}"], s, *WIN5[s]) for s in WIN5}
    nb = r.nbd1.replace("-", "")
    e_all = float(np.mean([MJ[i, j] for i, j in itertools.combinations(nb, 2)]))
    e_nat, e_nn = mean_e(st["b7"], st["b10"]), mean_e(st["b10"], st["b11"])
    return dict(b7=st["b7"], b10=st["b10"], b11=st["b11"], e_nat=e_nat, e_nn=e_nn, dE=e_nn - e_nat,
                e_7_11=mean_e(st["b7"], st["b11"]),
                dE_win5_sum=sum(MJ[i, j] for i in w5["b10"] for j in w5["b11"])
                - sum(MJ[i, j] for i in w5["b10"] for j in w5["b7"]),
                e_nbd1_allpairs=e_all, dE_norm=(e_nn - e_nat) / abs(e_all))


ok = Q[Q.qc == "ok"].copy()
ok = pd.concat([ok.reset_index(drop=True), pd.DataFrame([energies(r) for _, r in ok.iterrows()])], axis=1)
Q = Q.merge(ok[["entry"] + [c for c in ok.columns if c not in Q.columns]], on="entry", how="left")
Q.drop(columns=["nbd1"]).to_csv(OUT / "margin_candidates.tsv", sep="\t", index=False)

# one sequence per proteome
ok = ok.merge(P[["proteome", "group"]], on="proteome")
ok["rank_key"] = list(zip(ok.reviewed != "reviewed", -ok.ident_rli1_nbd1))
sel = ok.sort_values("rank_key").drop_duplicates("proteome").drop(columns="rank_key")
allc = ok.groupby("proteome").agg(n_copies_qc=("entry", "size"), dE_allcopies=("dE", "mean"))
M = P.merge(sel.drop(columns=["group"]), on="proteome").merge(allc, on="proteome")

# 729 strand definitions (each end -1, 0, +1)
shifts = list(itertools.product((-1, 0, 1), repeat=6))
arr = np.zeros((len(M), len(shifts)))
for i, r in enumerate(M.itertuples()):
    win = {"b7": r.seq_b7, "b10": r.seq_b10, "b11": r.seq_b11}
    for j, d in enumerate(shifts):
        b7 = strand(win["b7"], "b7", 105 + d[0], 110 + d[1])
        b10 = strand(win["b10"], "b10", 273 + d[2], 277 + d[3])
        b11 = strand(win["b11"], "b11", 290 + d[4], 297 + d[5])
        arr[i, j] = mean_e(b10, b11) - mean_e(b7, b10)
np.save(OUT / "margin_shifts.npy", arr)
pd.DataFrame(shifts, columns=["b7_start", "b7_end", "b10_start", "b10_end", "b11_start", "b11_end"]).to_csv(
    OUT / "margin_shifts_index.tsv", sep="\t", index=False)

# redundancy clusters within each group
for thr in (0.9, 0.7, 0.5):
    lab = {}
    for g, sub in M.groupby("group"):
        d = ALN / f"mmseqs_{g}_{int(thr * 100)}"
        d.mkdir(exist_ok=True)
        fa = d / "in.fasta"
        fa.write_text("".join(f">{r.entry}\n{cand.set_index('Entry').Sequence[r.entry]}\n"
                              for r in sub.itertuples()))
        subprocess.run([str(MMSEQS), "easy-cluster", str(fa), str(d / "res"), str(d / "tmp"), "--min-seq-id",
                        str(thr), "-c", "0.8", "--cov-mode", "0", "--threads", str(a.threads), "-v", "1"],
                       check=True)
        cl = pd.read_csv(d / "res_cluster.tsv", sep="\t", header=None, names=["rep", "member"])
        lab.update({m: f"{g}:{rep}" for rep, m in zip(cl.rep, cl.member)})
    M[f"cluster{int(thr * 100)}"] = M.entry.map(lab)
M.drop(columns=["nbd1"]).to_csv(OUT / "margin_proteomes.tsv", sep="\t", index=False)
print(Q.qc.value_counts().to_string())
print(M.group.value_counts().to_string())
print(M.groupby("group")[["dE", "e_nat", "e_nn"]].median().round(3).to_string())
