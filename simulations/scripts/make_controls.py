#!/usr/bin/env python3
"""Job lists of the two controls of the b11-b12 hold and release, from the hold runs' job lists and release times.

Source: 10_hold_release/scripts/make_controls.py of the lab project, copied unchanged except for paths.

    timed     the same b11-b12 hold, released at a preset time instead of when b7-b10 forms (--release-on none). Each run
              gets the release time of the triggered hold run from the next starting structure (sorted run keys shifted
              by 3, cyclic), so the hold lengths have the distribution of the triggered runs but no link to the run's
              own b7-b10.
    holdA10   a segment away from the sheet held instead, with the same b7-b10 trigger and timeout: helix a10 and the
              a10-a11 loop, sce 204-222 / pab 194-212 (aligned starts, 19 residues). Its native contacts are all with
              helices a8-a12 and loops; the masked attraction matches the b11-b12 hold (native wells sce 71 contacts,
              sum A 76.7 vs 83, 87.1; non-native sum eps 1262 vs 1415; pab 77, 79.6 vs 79, 78.8; 1146 vs 1171).
Same starts, seeds, cap and stop rule as the hold runs (and the 09 H100 runs).
-> joblists/{sce,pab}_H100_controls.txt (from joblists/{sce,pab}_H100_hold.txt)

Usage (from the simulations folder): python scripts/make_controls.py
(after the hold runs and hold_compare.py: needs results/hold_runs.csv)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import JOBLISTS, RESULTS  # noqa: E402

HAIRPIN = {"sce": "289-307", "pab": "282-300"}
A10 = {"sce": "204-222", "pab": "194-212"}
SHIFT, DT = 3, 0.0005


def main() -> None:
    rel = pd.read_csv(RESULTS / "hold_runs.csv")
    rel = rel[rel.cond == "hold"] if "cond" in rel else rel
    for s in ("sce", "pab"):
        lines = [x for x in (JOBLISTS / f"{s}_H100_hold.txt").read_text().splitlines()
                 if x and not x.startswith("#")]
        r = rel[rel.system == s].sort_values("key")
        keys = list(r.key)
        t_of = dict(zip(r.key, r.t_release))
        timed, a10 = [], []
        for x in lines:
            assert f"--hold {HAIRPIN[s]} --release-on b7-b10 --release-hold 10 --hold-max 20000000" in x, x
            key = re.search(r"/(s\d\d_\d+) ", x).group(1)
            t = t_of[keys[(keys.index(key) + SHIFT) % len(keys)]]
            timed.append(x.replace(f"{s}_H100_hold/", f"{s}_H100_timed/").replace(
                "--release-on b7-b10 --release-hold 10 --hold-max 20000000",
                f"--release-on none --hold-max {int(round(t / DT))}"))
            a10.append(x.replace(f"{s}_H100_hold/", f"{s}_H100_holdA10/").replace(
                f"--hold {HAIRPIN[s]} ", f"--hold {A10[s]} "))
        head = (f"# {s} hold controls (make_controls.py): timed = b11-b12 {HAIRPIN[s]} released at the release time of "
                f"the triggered run {SHIFT} keys on; holdA10 = {A10[s]} held, released on b7-b10 as the hold runs")
        (JOBLISTS / f"{s}_H100_controls.txt").write_text("\n".join([head] + timed + a10) + "\n")
        print(s, len(timed), "timed,", len(a10), "holdA10")


if __name__ == "__main__":
    main()
