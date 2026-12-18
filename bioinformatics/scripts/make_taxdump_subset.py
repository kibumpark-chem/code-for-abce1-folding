#!/usr/bin/env python3
"""Cut the NCBI taxonomy dump down to what prepare.py reads, so that the shipped snapshot (data/raw/taxdump) is small.

prepare.py reads nodes.dmp (parent, rank), merged.dmp and the scientific names of names.dmp, and only walks up from the
taxa of raw/proteomes.tsv. Kept here, as unchanged lines of the full dump: every ancestor of those taxa (after the
merged-id mapping) in nodes.dmp, their scientific-name lines in names.dmp, and the merged.dmp lines of those taxa.
prepare.py gives the same ranks with the subset as with the full dump.

The full dump: https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz (the paper used the release of 2026-11-02).

Usage: python -I scripts/make_taxdump_subset.py <full taxdump dir> <proteomes.tsv> <output dir>
"""

import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("full", type=Path, help="directory containing the unpacked full NCBI taxdump")
ap.add_argument("proteomes", type=Path, help="proteomes.tsv from fetch.py")
ap.add_argument("out", type=Path, help="output directory for the subset taxdump")
a = ap.parse_args()
full, proteomes, out = a.full, a.proteomes, a.out
out.mkdir(parents=True, exist_ok=True)
taxa = set(pd.read_csv(proteomes, sep="\t")["Organism Id"].astype(int))

merged_lines, merged = [], {}
for line in open(full / "merged.dmp"):
    p = line.split("\t|\t")
    old = int(p[0])
    if old in taxa:
        merged_lines.append(line)
        merged[old] = int(p[1].split("\t")[0])

parent, lines = {}, {}
for line in open(full / "nodes.dmp"):
    p = line.split("\t|\t")
    parent[int(p[0])] = int(p[1])
    lines[int(p[0])] = line
keep = set()
for t in taxa:
    t = merged.get(t, t)
    while t in parent and t not in keep:
        keep.add(t)
        if t == 1:
            break
        t = parent[t]

with open(out / "nodes.dmp", "w") as f:
    f.writelines(lines[t] for t in sorted(keep))
with open(out / "merged.dmp", "w") as f:
    f.writelines(merged_lines)
with open(out / "names.dmp", "w") as f:
    for line in open(full / "names.dmp"):
        p = line.split("\t|\t")
        if int(p[0]) in keep and p[3].startswith("scientific name"):
            f.write(line)
print(f"{len(taxa)} proteome taxa, {len(merged_lines)} merged, {len(keep)} nodes kept -> {out}")
