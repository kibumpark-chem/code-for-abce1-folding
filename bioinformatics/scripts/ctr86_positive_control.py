#!/usr/bin/env python3
"""Positive control of verify_ctr86.py: does the same search find Ctr86 in proteomes known to have it, when that
proteome's own Ctr86 is left out of the family database (so the hit must come from other species)?

Source: 13_genome_margin/scripts/ctr86_positive_control.py of the lab project, copied unchanged except for the path of
DIAMOND (PATH or the DIAMOND environment variable).

Picks one reference proteome with an IPR051374 protein per major eukaryotic clade (largest BUSCO), runs the forward
search against the family minus that proteome's entries and the reciprocal search against human / yeast /
Arabidopsis, as verify_ctr86.py. Writes out/ctr86_positive_control.tsv.

Usage: python -I scripts/ctr86_positive_control.py <root> [--threads 12]   (network and DIAMOND)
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
ap.add_argument("--threads", type=int, default=12)
a = ap.parse_args()
ROOT = Path(a.root).resolve()
RAW, OUT = ROOT / "raw", ROOT / "out"
FA, WORK = RAW / "proteomes_fasta", OUT / "ctr86_check"
DIAMOND = os.environ.get("DIAMOND", "diamond")          # on PATH, or the full path
CLADES = ["Metazoa", "Fungi", "Viridiplantae", "Stramenopiles", "Alveolata", "Discoba", "Amoebozoa", "Rhodophyta",
          "Metamonada", "Rhizaria", "Haptista", "Cryptophyceae"]
REF_CTR86 = {"B1AHE3", "B1AHE4", "O81325", "P25355", "Q9UBB4"}


def ups(s):
    return re.findall(r"(UP\d+)", str(s))


def acc(h):
    m = re.match(r"(?:sp|tr)\|([^|]+)\|", h)
    return m.group(1) if m else h


P = pd.read_csv(RAW / "proteomes.tsv", sep="\t")
P["busco_C"] = P.BUSCO.str.extract(r"C:([\d.]+)%").astype(float)
C = pd.read_csv(RAW / "ctr86.tsv", sep="\t")
C["up"] = C.Proteomes.map(ups)
own = C.explode("up").groupby("up").Entry.apply(set)
picks = []
for cl in CLADES:
    sub = P[P["Taxonomic lineage"].str.contains(rf"\b{cl}\b") & P["Proteome Id"].isin(own.index)
            & ~P["Proteome Id"].isin(["UP000005640", "UP000002311", "UP000006548"])]
    if len(sub):
        picks.append(sub.sort_values("busco_C", ascending=False).iloc[0])
rows = []
for r in picks:
    up = r["Proteome Id"]
    path = FA / f"{up}.fasta.gz"
    if not path.exists():
        url = "https://rest.uniprot.org/uniprotkb/stream?" + urllib.parse.urlencode(
            {"query": f"proteome:{up}", "format": "fasta", "compressed": "true"})
        with urllib.request.urlopen(url, timeout=900) as fo:
            path.write_bytes(fo.read())
    fam = WORK / f"pc_{up}.family.fasta"
    fam.write_text("".join(f">{x.Entry}\n{x.Sequence}\n" for x in C.itertuples() if up not in x.up))
    subprocess.run([DIAMOND, "makedb", "--in", str(fam), "-d", str(WORK / f"pc_{up}"), "--quiet"], check=True)
    hits = WORK / f"pc_{up}.vs_family.tsv"
    subprocess.run([DIAMOND, "blastp", "-q", str(path), "-d", str(WORK / f"pc_{up}"), "-o", str(hits),
                    "--ultra-sensitive", "-e", "1e-5", "-k", "1", "-p", str(a.threads), "--quiet",
                    "-f", "6", "qseqid", "sseqid", "pident", "evalue", "bitscore"], check=True)
    h = pd.read_csv(hits, sep="\t", header=None, names=["q", "s", "pid", "e", "bits"])
    want = set(h.q)
    cand = WORK / f"pc_{up}.cand.fasta"
    with gzip.open(path, "rt") as fi, open(cand, "w") as fo:
        keep = False
        for line in fi:
            if line.startswith(">"):
                keep = line[1:].split()[0] in want
            if keep:
                fo.write(line)
    back = WORK / f"pc_{up}.vs_refs.tsv"
    subprocess.run([DIAMOND, "blastp", "-q", str(cand), "-d", str(WORK / "references"), "-o", str(back),
                    "--ultra-sensitive", "-k", "1", "-p", str(a.threads), "--quiet",
                    "-f", "6", "qseqid", "sseqid", "pident", "evalue", "bitscore"], check=True)
    b = pd.read_csv(back, sep="\t", header=None, names=["q", "s", "pid", "e", "bits"]).drop_duplicates("q")
    conf = {acc(q) for q, s in zip(b.q, b.s) if acc(s) in REF_CTR86}
    rows.append(dict(proteome=up, organism=r.Organism, interpro_ctr86=";".join(sorted(own[up])),
                     confirmed=";".join(sorted(conf)), recovered=bool(conf & own[up]), other_confirmed=len(conf - own[up])))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT / "ctr86_positive_control.tsv", sep="\t", index=False)
print("recovered", sum(r["recovered"] for r in rows), "of", len(rows))
