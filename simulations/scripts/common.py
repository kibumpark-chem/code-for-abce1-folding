"""Shared paths and helpers of the simulation scripts.

ROOT is the simulations folder (override with the environment variable SMOG_ROOT). Every path in the job lists, run
records (<run>.json) and analysis tables is relative to ROOT, and the scripts are run with ROOT as working directory.
RUNS (runs/: one folder per condition, <system>_<model>[_tag]) and RESULTS (results/) can be set with the environment
variables of the same names, relative to ROOT.

The functions below are copied unchanged from the lab scripts the paper's runs were made and analysed with:
    THREE, mj_table   scripts/make_weighted_model.py (MIYS960101 read from inputs/aaindex3_MIYS960101.txt, the
                      MIYS960101 entry of the AAindex aaindex3 file, cut out unchanged)
    elements          scripts/msm.py (native DSSP elements of the NBD1 model, mdtraj)
    NBOOT, rmst, ci   08_nonnative/scripts/nn_stats.py
"""

from __future__ import annotations

import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("SMOG_ROOT", Path(__file__).resolve().parents[1])).resolve()
INPUTS = ROOT / "inputs"
RUNS = ROOT / os.environ.get("RUNS", "runs")
RESULTS = ROOT / os.environ.get("RESULTS", "results")
JOBLISTS = ROOT / "joblists"
AAINDEX3 = INPUTS / "aaindex3_MIYS960101.txt"
THREE = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I",
             LEU="L", LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")


def mj_table(entry: str = "MIYS960101") -> dict[tuple[str, str], float]:
    lines = AAINDEX3.read_text().splitlines()
    k = lines.index(f"H {entry}")
    m = next(i for i in range(k, len(lines)) if lines[i].startswith("M "))
    order = "ARNDCQEGHILKMFPSTWYV"
    table = {}
    for r, line in enumerate(lines[m + 1:m + 21]):
        for c, v in enumerate(line.split()):
            table[order[r], order[c]] = table[order[c], order[r]] = float(v)
    return table


def elements(system: str) -> list[tuple[str, int, int]]:
    """(name, first, last) bead index of the DSSP strands (>= 3 residues) and helices (>= 5) of the native."""
    import mdtraj as md

    t = md.load(str(INPUTS / "smog2" / f"{system}_nbd1.adj.pdb"))
    ss = md.compute_dssp(t, simplified=True)[0]
    out, nb, na, i = [], 0, 0, 0
    for k, g in itertools.groupby(ss):
        n = len(list(g))
        if (k == "E" and n >= 3) or (k == "H" and n >= 5):
            nb, na = nb + (k == "E"), na + (k == "H")
            out.append((f"b{nb}" if k == "E" else f"a{na}", i, i + n - 1))
        i += n
    assert (nb, na) == (8, 9), (system, nb, na)
    return out


NBOOT = 2000


def rmst(t: np.ndarray, e: np.ndarray, h: float) -> float:
    """Area under the Kaplan-Meier survival curve from 0 to h."""
    s, area, last = 1.0, 0.0, 0.0
    for u in np.unique(t[e & (t < h)]):
        area += s * (u - last)
        s *= 1 - ((t == u) & e).sum() / (t >= u).sum()
        last = u
    return area + s * (h - last)


def ci(x: pd.Series) -> tuple[float, float]:
    """95 % interval of bootstrap values that may contain inf (kept) or nan (dropped: inf/inf)."""
    return tuple(np.quantile(x.dropna().values, [0.025, 0.975], method="inverted_cdf"))
