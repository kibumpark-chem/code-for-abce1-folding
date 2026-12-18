#!/usr/bin/env python3
"""What holds the half-zipped b7-b10 trap (macrostate half, analyze_strands.py) in the Rli1 hydrophobic-model runs:
share of half-zipped frames and of native frames with each b7-b10 register pair formed (C-alpha-C-alpha <= 6.5 A)
and with the three non-native latch contacts within 6 A.

Sources, copied unchanged except for paths and imports:
    frames()  09_nonnative_full/scripts/trap_contacts.py of the lab project: frames labelled half (cored labels, T 1.05)
              and frames of the native state (the last 500 tau of runs that stopped on it), evenly thinned to every
              (n // 4000)-th frame (4,596 half-zipped and 932 native frames)
    main()    register_pairs() of manuscript/figures/publication/scripts/extract_data.py, Rli1 rows only (the
              PaABCE1 hydrophobic-model runs reach the half-zipped state too rarely)
-> results/register_pairs.csv

Usage (from the simulations folder, after analyze_strands.py frames + fold; needs the trajectories):
    python scripts/register_pairs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mdtraj as md
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_strands as ns  # noqa: E402

MAX_FRAMES = 4000                      # per macrostate and model, evenly thinned
FIRST = 78


def frames(system: str, model: str) -> tuple[md.Trajectory, md.Trajectory]:
    half, nat = [], []
    for r in ns.runs(("fold",)):
        if r["system"] != system or r["model"] != model or abs(r["T"] - 1.05) > 1e-6:
            continue
        lab = ns.cored(ns.macro_labels(ns.load(r)), r["frame_tau"])
        meta = json.loads(ns.suf(ns.P / r["run"], ".json").read_text())
        tr = md.load(str(ns.P / (r["run"] + ".dcd")), top=str(ns.suf(ns.P / meta["model"], ".gro")))
        h = np.nonzero(lab == ns.MACROS.index("half"))[0]
        if len(h):
            half.append(tr[h])
        if "native state" in ns.suf(ns.P / r["run"], "_done.txt").read_text():
            k = int(round(500 / r["frame_tau"]))
            last = np.arange(len(lab) - k, len(lab))
            nat.append(tr[last[lab[last] == ns.MACROS.index("N")]])
    out = []
    for x in (half, nat):
        t = md.join(x) if x else None
        out.append(t[:: max(1, t.n_frames // MAX_FRAMES)] if t is not None else None)
    return out[0], out[1]


def main() -> None:
    rows = []
    for s, model, latch in (("sce", "H100", [(106, 284), (105, 291), (275, 290)]),):
        th, tn = frames(s, model)
        reg = ns.register_pairs()[s]["b7-b10"]
        for kind, tr in (("half", th), ("N", tn)):
            d = md.compute_distances(tr, reg) * 10
            for (a, b), v in zip(reg, (d <= 6.5).mean(0)):
                rows.append(dict(system=s, model=model, state=kind, frames=tr.n_frames, kind_pair="β7–β10 register",
                                 res_i=int(a + FIRST), res_j=int(b + FIRST), share=float(v)))
            pr = np.array([(i - FIRST, j - FIRST) for i, j in latch])
            d = md.compute_distances(tr, pr) * 10
            for (i, j), v in zip(latch, (d < 6.0).mean(0)):
                rows.append(dict(system=s, model=model, state=kind, frames=tr.n_frames, kind_pair="non-native",
                                 res_i=i, res_j=j, share=float(v)))
    out = ns.OUT / "register_pairs.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6g")
    print(out)


if __name__ == "__main__":
    main()
