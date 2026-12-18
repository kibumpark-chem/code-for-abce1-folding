#!/usr/bin/env python3
"""Download the inputs of the genome-wide MJ-margin analysis from UniProt (REST, stream endpoint) into raw/.

Source: 13_genome_margin/scripts/fetch.py of the lab project, copied unchanged except for the usage line.

    raw/proteomes.tsv     UniProt reference proteomes of Eukaryota (2759) and Archaea (2157): id, organism, taxon,
                          lineage, BUSCO, CPD (completeness class), protein count
    raw/abce1.tsv         UniProtKB entries of InterPro IPR013283 (RLI1 = ABCE1 family) in reference proteomes of
                          eukaryotes and archaea, with proteome, length and sequence
    raw/ctr86.tsv         UniProtKB entries of InterPro IPR051374 (Ataxin-10 / CTR86 family) in reference proteomes
                          (all taxa)
    raw/release.txt       UniProt release of each download

Usage: python -I scripts/fetch.py <raw dir>   (e.g. a new folder; the shipped download is data/raw)
"""

import argparse
import urllib.parse
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("raw", type=Path, help="output folder (e.g. new/raw; the shipped download is data/raw)")
a = ap.parse_args()

BASE = "https://rest.uniprot.org"
RAW = a.raw.resolve()
RAW.mkdir(parents=True, exist_ok=True)

JOBS = {
    "proteomes.tsv": ("proteomes", "(proteome_type:REFERENCE) AND ((taxonomy_id:2759) OR (taxonomy_id:2157))",
                      "upid,organism,organism_id,lineage,busco,cpd,protein_count,genome_assembly"),
    "abce1.tsv": ("uniprotkb", "(xref:interpro-IPR013283) AND (keyword:KW-1185) AND ((taxonomy_id:2759) OR "
                               "(taxonomy_id:2157))",
                  "accession,id,reviewed,protein_name,gene_names,organism_name,organism_id,xref_proteomes,length,"
                  "fragment,sequence"),
    "ctr86.tsv": ("uniprotkb", "(xref:interpro-IPR051374) AND (keyword:KW-1185)",
                  "accession,id,reviewed,protein_name,gene_names,organism_name,organism_id,xref_proteomes,length,"
                  "fragment,sequence"),
}

log = []
for name, (db, query, fields) in JOBS.items():
    url = f"{BASE}/{db}/stream?" + urllib.parse.urlencode({"query": query, "fields": fields, "format": "tsv"})
    with urllib.request.urlopen(url, timeout=600) as r:
        body = r.read()
        rel = r.headers.get("X-UniProt-Release", "?")
    (RAW / name).write_bytes(body)
    n = body.count(b"\n") - 1
    log.append(f"{name}\t{n} rows\tUniProt release {rel}\t{query}")
    print(log[-1])
(RAW / "release.txt").write_text("\n".join(log) + "\n")
