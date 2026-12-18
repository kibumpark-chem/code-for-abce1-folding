#!/usr/bin/env python3
"""Check that eukaryotic proteomes without an InterPro IPR051374 (Ataxin-10 / CTR86) entry really lack Ctr86.

Source: 13_genome_margin/scripts/verify_ctr86.py of the lab project, copied unchanged except for the path of DIAMOND
(PATH or the DIAMOND environment variable).

A proteome without the InterPro family may still encode a divergent Ctr86 that InterProScan did not assign. For every
eukaryotic reference proteome that has ABCE1, no IPR051374 protein and BUSCO completeness >= --busco (the only ones
the margin analysis may call "Ctr86 absent"):
  1. download its proteome from UniProt (raw/proteomes_fasta/<UP>.fasta.gz);
  2. DIAMOND blastp (ultra-sensitive) of the proteome against all IPR051374 sequences: candidates with E < 1e-5;
  3. reciprocal check: each candidate against the full reference proteomes of human, S. cerevisiae and A. thaliana;
     the candidate is a Ctr86 if its best hit there is that species' IPR051374 protein (ATXN10 / CTR86), and not an
     ARM-repeat paralog (importins etc.).
Writes out/ctr86_verification.tsv (one row per proteome: candidates, confirmed Ctr86, best evidence).

Usage: python -I scripts/verify_ctr86.py <root: folder with raw/ and out/> [--busco 90] [--threads 12]
(downloads proteome FASTAs from UniProt into <root>/raw/proteomes_fasta; needs network and DIAMOND)
"""

import argparse
import gzip
import os
import re
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--busco", type=float, default=90.0)
ap.add_argument("--threads", type=int, default=12)
a = ap.parse_args()
ROOT = Path(a.root).resolve()
RAW, OUT = ROOT / "raw", ROOT / "out"
FA = RAW / "proteomes_fasta"
FA.mkdir(exist_ok=True)
WORK = OUT / "ctr86_check"
WORK.mkdir(parents=True, exist_ok=True)
DIAMOND = os.environ.get("DIAMOND", "diamond")          # on PATH, or the full path
REFS = {"UP000005640": "human", "UP000002311": "S. cerevisiae", "UP000006548": "A. thaliana"}


def ups(s):
    return re.findall(r"(UP\d+)", str(s))


def download(up: str) -> Path:
    path = FA / f"{up}.fasta.gz"
    if not path.exists() or path.stat().st_size < 1000:
        url = "https://rest.uniprot.org/uniprotkb/stream?" + urllib.parse.urlencode(
            {"query": f"proteome:{up}", "format": "fasta", "compressed": "true"})
        with urllib.request.urlopen(url, timeout=900) as r:
            path.write_bytes(r.read())
    return path


P = pd.read_csv(RAW / "proteomes.tsv", sep="\t")
A = pd.read_csv(RAW / "abce1.tsv", sep="\t")
C = pd.read_csv(RAW / "ctr86.tsv", sep="\t")
P["busco_C"] = P.BUSCO.str.extract(r"C:([\d.]+)%").astype(float)
has_abce1 = {u for s in A.Proteomes for u in ups(s)}
has_ctr86 = {u for s in C.Proteomes for u in ups(s)}
euk = P["Taxonomic lineage"].str.contains("Eukaryota")
todo = P[euk & P["Proteome Id"].isin(has_abce1) & ~P["Proteome Id"].isin(has_ctr86) & (P.busco_C >= a.busco)]
print(f"{len(todo)} Ctr86-negative eukaryotic proteomes with BUSCO >= {a.busco} to check")

# Ctr86 family database and reference proteomes
fam = WORK / "ctr86_family.fasta"
fam.write_text("".join(f">{r.Entry}\n{r.Sequence}\n" for r in C.itertuples()))
subprocess.run([DIAMOND, "makedb", "--in", str(fam), "-d", str(WORK / "ctr86_family"), "--quiet"], check=True)
ref_fa = WORK / "references.fasta"
with open(ref_fa, "w") as fo:
    for up in REFS:
        with gzip.open(download(up), "rt") as fi:
            fo.write(fi.read())
subprocess.run([DIAMOND, "makedb", "--in", str(ref_fa), "-d", str(WORK / "references"), "--quiet"], check=True)
ref_ctr86 = set(C[C.Proteomes.map(lambda s: bool(set(ups(s)) & set(REFS)))].Entry)
print("reference Ctr86 proteins:", sorted(ref_ctr86))


def acc(h: str) -> str:
    m = re.match(r"(?:sp|tr)\|([^|]+)\|", h)
    return m.group(1) if m else h


from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(8) as ex:                       # fetch every proteome first, 8 at a time
    list(ex.map(download, todo["Proteome Id"]))
print("downloaded", flush=True)


def forward(k_r):
    k, r = k_r
    up = r._1
    fa = download(up)
    hits = WORK / f"{up}.vs_family.tsv"
    if not hits.exists():
        subprocess.run([DIAMOND, "blastp", "-q", str(fa), "-d", str(WORK / "ctr86_family"), "-o", str(hits),
                        "--ultra-sensitive", "-e", "1e-5", "-k", "1", "-p", "4", "--quiet",
                        "-f", "6", "qseqid", "sseqid", "pident", "length", "evalue", "bitscore", "qlen"], check=True)
    h = pd.read_csv(hits, sep="\t", header=None, names=["q", "s", "pid", "len", "e", "bits", "qlen"]) \
        if hits.stat().st_size else pd.DataFrame(columns=["q", "s", "pid", "len", "e", "bits", "qlen"])
    h["proteome"] = up
    seqs = []
    if len(h):
        want = set(h.q)
        with gzip.open(fa, "rt") as fi:
            keep = False
            for line in fi:
                if line.startswith(">"):
                    keep = line[1:].split()[0] in want
                if keep:
                    seqs.append(line)
    print(f"[{k}/{len(todo)}] {up} {r.Organism[:40]:40s} candidates {len(h):3d}", flush=True)
    return h, "".join(seqs)


with ThreadPoolExecutor(3) as ex:                       # forward searches, three at a time
    res = list(ex.map(forward, enumerate(todo.itertuples(), 1)))
H = pd.concat([h for h, _ in res], ignore_index=True)
cand = WORK / "all_candidates.fasta"
cand.write_text("".join(f for _, f in res))
back = WORK / "all_candidates.vs_refs.tsv"                # one reciprocal search for every candidate
subprocess.run([DIAMOND, "blastp", "-q", str(cand), "-d", str(WORK / "references"), "-o", str(back),
                "--ultra-sensitive", "-k", "1", "-p", str(a.threads), "--quiet",
                "-f", "6", "qseqid", "sseqid", "pident", "evalue", "bitscore"], check=True)
B = pd.read_csv(back, sep="\t", header=None, names=["q", "s", "pid", "e", "bits"])
B["s_acc"] = B.s.map(acc)
best_back = B.drop_duplicates("q").set_index("q")
rows = []
for r in todo.itertuples():
    up = r._1
    h = H[H.proteome == up].sort_values("bits", ascending=False)
    conf = [q for q in h.q if q in best_back.index and best_back.s_acc[q] in ref_ctr86]
    best = ""
    if len(h):
        t = h.iloc[0]
        best = (f"{acc(t.q)} -> {acc(t.s)} (E {t.e:.1g}, {t.pid:.0f}% id); back: "
                f"{best_back.s_acc[t.q] if t.q in best_back.index else 'none'}")
    rows.append(dict(proteome=up, organism=r.Organism, busco_C=r.busco_C, candidates=len(h),
                     confirmed_ctr86=len(conf), confirmed_acc=";".join(map(acc, conf)), best=best, lineage=r._4))
pd.DataFrame(rows).to_csv(OUT / "ctr86_verification.tsv", sep="\t", index=False)
print("confirmed in", sum(r["confirmed_ctr86"] > 0 for r in rows), "of", len(rows), flush=True)
