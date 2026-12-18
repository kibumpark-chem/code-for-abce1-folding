#!/usr/bin/env python
"""SMOG 2 C-alpha model with MJ-weighted native contacts plus MJ non-native attraction (build_model.py).

The two models of the paper (run from the simulations folder):
    python scripts/build_model.py --system sce --lam 1.0 --pairs hyd   -> models/sce_H100.{gro,top,xml,nn.csv}
    python scripts/build_model.py --system sce --lam 0                  -> models/sce_L000.*   (no non-native wells)
(and the same with --system pab). H100 = hydrophobic non-native attraction at lambda 1; L000 = the MJ-weighted
Gaussian Go model without non-native attraction (lambda 0).

Source: 08_nonnative/scripts/make_nn_model.py of the lab project, copied unchanged except for paths and imports (the
comment that names make_nn_model.py inside the written .xml is kept, so the models are byte-identical to the ones the
runs used). The other options (--pairs beta / all, --drop) are the model variants of the lab project; they are not used
in the paper.

Strands use the manuscript (full-length ABCE1) numbering b5-b12 = DSSP b1-b8 of the NBD1 model (inputs/strand_pairings.csv).

Native part: SMOG 2 -CAgaussian of the same native (inputs/smog2/<system>_nbd1_CAg.*: the 722 / 690 shadow contacts of the
10-12 model, Gaussian wells of Lammert, Schug & Onuchic 2009, sigma 0.05 nm, excluded volume (0.4 nm)^12 inside the
contact term). Each well depth A_ij is the MJ weight w_ij = e_MJ(a_i, a_j) / <e_MJ> (mean over the native contacts; checked
against inputs/smog2/<system>_nbd1_CA_MJ.weights.csv), so the native energy is again -N_contacts eps. A Gaussian contact has its own repulsion,
so a native pair with a long r0 does not forbid the two beads from coming close; the 10-12 form would (5 (r0/r)^12 - ...
is thousands of eps for r = r0 / 2), which blocks alternative pairings such as b10 on b11 (pab has one b10-b11 native
contact, r0 1.03 nm, sce none).

Non-native part: every pair of beta residues (native DSSP strands extended by --flank residues at both ends) in two
different strands with |i - j| >= 4 gets
    V_nn = -eps_nn exp(-(r - r_nn)^2 / (2 sigma^2)),   eps_nn = lam * e_MJ(a_i, a_j) / <e_MJ>,
r_nn = 0.50 nm (median CA-CA of the native sheet's register pairs 0.51 nm, nearest partner 0.48 nm), sigma = 0.05 nm
(the native Gaussian width). Pairs that are native contacts with r0 <= --r-dual keep only their native well (they already
attract at strand-pairing distance); native pairs with a longer r0 get both wells (two-basin pair). These pairs stay in
the generic 0.4 nm repulsion. lam = 1: a beta-beta residue pair attracts with the same MJ energy whether or not the
contact is native; lam = 0 is the plain MJ-weighted Gaussian Go model. --drop removes the wells of the named strand
pairs (in silico "chaperone" control: b10:b11 removes only the b10-b11 non-native attraction).

--pairs sets which residue pairs get V_nn (same form, same MJ strength; the other two are 09_nonnative_full's models):
    beta  the beta-strand pairs above (prefix L, 08_nonnative)
    hyd   every pair of hydrophobic residues (A V L I M F W Y) anywhere in the chain, |i - j| >= 4 (prefix H): the
          sequence-defined set of the native-centric models with non-native hydrophobic interactions (Zarrine-Afsar
          et al. 2008, Zhang & Chan 2010, Chen & Chan 2015 use exactly these eight residues)
    all   every pair with |i - j| >= 4 (prefix A): MJ attraction for all non-native pairs
In every scheme --drop removes the pairs with one residue in each named strand (DSSP +- flank).

    python scripts/build_model.py --system sce --lam 1.0 --pairs hyd   -> models/sce_H100.*
"""

from __future__ import annotations

import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import INPUTS, ROOT, THREE, mj_table  # noqa: E402

P = ROOT

FIRST_RES = 78
FIRST = {"sce": 78, "pab": 78}                         # PDB residue of bead 1 (each protein's own numbering)
R_NN, SIGMA_NN = 0.50, 0.05
NATIVE_TYPE, NN_TYPE = "contact_gaussian", "nonnative_gaussian"
PREFIX = {"beta": "L", "hyd": "H", "all": "A"}
HYDROPHOBIC = set("AVLIMFWY")


def strands(system: str) -> dict[str, tuple[int, int]]:
    """Manuscript strand name -> (first, last) PDB residue of the native DSSP strand."""
    d = pd.read_csv(P / "inputs" / "strand_pairings.csv")
    out = {}
    for s in d.loc[d.system == system, "strands"]:
        for part in s.split(", "):
            name, rng, _ = part.split()
            lo, hi = map(int, rng.split("-"))
            out[f"b{int(name[1:]) + 4}"] = (lo, hi)
    return dict(sorted(out.items(), key=lambda kv: kv[1]))


def elements(system: str) -> dict[int, str]:
    """PDB residue -> native DSSP element in manuscript numbering (b5-b12, a5-a13); loop residues are absent."""
    from common import elements as dssp  # NBD1-local b1-b8, a1-a9

    return {k + FIRST[system]: f"{name[0]}{int(name[1:]) + 4}" for name, lo, hi in dssp(system)
            for k in range(lo, hi + 1)}


def suf(prefix: Path, ext: str) -> Path:
    """prefix + ext; Path.with_suffix would eat a dot inside the prefix."""
    return prefix.parent / (prefix.name + ext)


def gaussian_contacts(xml: Path) -> pd.DataFrame:
    rows = []
    for ct in ET.parse(xml).getroot().iter("contacts_type"):
        if ct.attrib["name"] != NATIVE_TYPE:
            continue
        for it in ct.iter("interaction"):
            rows.append(dict(i=int(it.attrib["i"]), j=int(it.attrib["j"]), A=float(it.attrib["A"]),
                             r0=float(it.attrib["r0"]), sigmaG=float(it.attrib["sigmaG"]), a=float(it.attrib["a"])))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--system", choices=list(FIRST), required=True)
    ap.add_argument("--lam", type=float, required=True, help="non-native strength relative to MJ-weighted native")
    ap.add_argument("--flank", type=int, default=1, help="residues added at both ends of every DSSP strand")
    ap.add_argument("--r-dual", type=float, default=0.75, help="nm; native pairs with r0 above this also get V_nn")
    ap.add_argument("--drop", nargs="*", default=[], help="strand pairs without non-native wells, e.g. b10:b11")
    ap.add_argument("--pairs", choices=list(PREFIX), default="beta", help="residue pairs that get V_nn (see above)")
    ap.add_argument("--outdir", type=Path, default=Path("models"), help="directory of the default output prefix "
                    "(relative paths from the simulations folder)")
    ap.add_argument("--out", type=Path, help="output prefix (default <outdir>/<system>_<L|H|A><100 lam>[_no..])")
    args = ap.parse_args()

    base = INPUTS / "smog2" / f"{args.system}_nbd1_CAg"
    drop = {tuple(sorted(p.split(":"), key=lambda s: int(s[1:]))) for p in args.drop}
    out = args.out or P / args.outdir / (f"{args.system}_{PREFIX[args.pairs]}{round(100 * args.lam):03d}"
                                         + "".join(f"_no{a[1:]}-{b[1:]}" for a, b in sorted(drop)))
    gro = base.with_suffix(".gro").read_text().splitlines()
    seq = [THREE[line[5:10].strip()] for line in gro[2:-1]]
    mj = mj_table()

    nat = gaussian_contacts(base.with_suffix(".xml"))
    nat["e_MJ"] = [mj[seq[i - 1], seq[j - 1]] for i, j in zip(nat.i, nat.j)]
    e_mean = nat.e_MJ.mean()
    nat["w"] = nat.e_MJ / e_mean
    ref = pd.read_csv(INPUTS / "smog2" / f"{args.system}_nbd1_CA_MJ.weights.csv")
    if not (np.array_equal(ref[["i", "j"]].values, nat[["i", "j"]].values) and np.allclose(ref.w, nat.w, atol=1e-4)):
        raise SystemExit("build_model: native contacts / MJ weights differ from the MJ-weighted 10-12 model")

    st = strands(args.system)
    owner = {}
    for name, (lo, hi) in st.items():
        for r in range(lo - args.flank, hi + args.flank + 1):
            if r in owner:
                raise SystemExit(f"make_nn_model: residue {r} in both {owner[r]} and {name}; lower --flank")
            owner[r] = name
    r0_of = {(i, j): r0 for i, j, r0 in zip(nat.i, nat.j, nat.r0)}
    el = elements(args.system)
    first = FIRST[args.system]
    res = sorted(owner) if args.pairs == "beta" else list(range(first, first + len(seq)))
    rows = []
    for x, ri in enumerate(res):
        for rj in res[x + 1:]:
            si, sj = owner.get(ri, ""), owner.get(rj, "")
            if rj - ri < 4 or (si and sj and tuple(sorted((si, sj), key=lambda s: int(s[1:]))) in drop):
                continue
            i, j = ri - first + 1, rj - first + 1                  # 1-based bead index (model starts at 78; sso 74)
            if (args.pairs == "beta" and si == sj) or \
                    (args.pairs == "hyd" and not {seq[i - 1], seq[j - 1]} <= HYDROPHOBIC):
                continue
            r0 = r0_of.get((i, j), np.nan)
            if r0 <= args.r_dual:
                continue
            e = mj[seq[i - 1], seq[j - 1]]
            rows.append(dict(i=i, j=j, res_i=ri, res_j=rj, strand_i=si, strand_j=sj, elem_i=el.get(ri, "loop"),
                             elem_j=el.get(rj, "loop"), aa_i=seq[i - 1], aa_j=seq[j - 1], e_MJ=e,
                             eps=args.lam * e / e_mean, native_r0=r0))
    nn = pd.DataFrame(rows)

    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".gro", ".top"):
        shutil.copy(base.with_suffix(ext), suf(out, ext))
    root = ET.Element("OpenSMOGforces")
    root.append(ET.Comment(
        f" make_nn_model.py: {args.system}, native SMOG2 CAgaussian contacts with MJ well depths (mean 1); "
        f"non-native {args.pairs} wells lam {args.lam}, flank {args.flank}, r_nn {R_NN} nm, sigma {SIGMA_NN} nm, "
        f"dropped {sorted(drop) or 'none'} "))
    cont = ET.SubElement(root, "contacts")
    ct = ET.SubElement(cont, "contacts_type", name=NATIVE_TYPE)
    ET.SubElement(ct, "expression", expr="A*((1+a/(A*r^12))*(1-exp(-(r-r0)^2/(2*sigmaG^2)))-1)")
    for p in ("A", "r0", "sigmaG", "a"):
        ET.SubElement(ct, "parameter").text = p
    for c in nat.itertuples():
        ET.SubElement(ct, "interaction", i=str(c.i), j=str(c.j), A=f"{c.w:.6e}", r0=f"{c.r0:.6e}",
                      sigmaG=f"{c.sigmaG:.6e}", a=f"{c.a:.6e}")
    if args.lam > 0 and len(nn):
        ct = ET.SubElement(cont, "contacts_type", name=NN_TYPE)
        ET.SubElement(ct, "expression", expr="-eps*exp(-(r-rnn)^2/(2*sig^2))")
        for p in ("eps", "rnn", "sig"):
            ET.SubElement(ct, "parameter").text = p
        for c in nn.itertuples():
            ET.SubElement(ct, "interaction", i=str(c.i), j=str(c.j), eps=f"{c.eps:.6e}", rnn=f"{R_NN:.6e}",
                          sig=f"{SIGMA_NN:.6e}")
    ET.indent(root, " ")
    ET.ElementTree(root).write(suf(out, ".xml"))
    nn.round(5).to_csv(suf(out, ".nn.csv"), index=False)

    by = nn[(nn.strand_i != "") & (nn.strand_j != "")].groupby(["strand_i", "strand_j"]).eps.agg(
        ["size", "mean", "sum"]) if len(nn) else None
    print(f"wrote {out}.{{gro,top,xml,nn.csv}}: {len(nat)} native contacts (w {nat.w.min():.2f}-{nat.w.max():.2f}), "
          f"{len(st)} strands +-{args.flank}, {len(nn)} non-native pairs ({int(nn.native_r0.notna().sum()) if len(nn) else 0}"
          f" two-basin), eps_nn mean {nn.eps.mean() if len(nn) else 0:.3f}, total {nn.eps.sum() if len(nn) else 0:.1f}")
    if len(nn) and args.pairs != "beta":
        kind = nn.elem_i.str[0].str.replace("l", "-") + nn.elem_j.str[0].str.replace("l", "-")
        print("  pairs by element (b strand, a helix, - loop): "
              + ", ".join(f"{k} {v}" for k, v in kind.map(lambda k: "".join(sorted(k))).value_counts().items()))
    if by is not None:
        for (a, b), r in by.iterrows():
            if (a, b) in {("b10", "b11"), ("b7", "b10"), ("b7", "b11")}:
                print(f"  {a}-{b}: {int(r['size'])} pairs, eps mean {r['mean']:.3f}, sum {r['sum']:.2f}")


if __name__ == "__main__":
    main()
