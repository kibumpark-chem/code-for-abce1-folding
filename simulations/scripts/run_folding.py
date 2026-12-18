#!/usr/bin/env python
"""Constant-temperature Langevin MD of a build_model.py model (Gaussian native + non-native) with OpenSMOG.

Source: 08_nonnative/scripts/run_md_nn.py of the lab project (every folding and T-scan run of the paper), copied
unchanged except for paths and imports. Twin of run_unfolding.py for the build_model.py models: the native contacts are
Gaussian (r0 is a parameter), and a second contact type "nonnative_gaussian" may be present. One trajectory per call.

Every --report-every steps one row goes to <out>.csv: Q (fraction of native contacts with r <= --q-ratio * r0), Rg,
C-alpha RMSD to the native, the potential energy split into native-contact, non-native and other terms, NN (beta-beta
non-native pairs of the model's .nn.csv within 0.6 nm) and m1011 (share of the five b10 DSSP residues whose nearest
b11 C-alpha, DSSP b11 +- 1, is within 0.65 nm; 0 in the native, where b7 sits between them, min 0.91 nm). Frames go
to <out>.dcd every --traj-every steps; the last frame to <out>_final.pdb. --stop-native ends the run once the native
state of the analysis (analyze_strands.py: b7 on b10 and b11, edge b5-b6 and b6-b12 docked, each pairing with at least half
of its register pairs within 0.65 nm) has held for --stop-hold reports, so the edge step is not censored by a Q stop.

--hold A-B (residues, manuscript numbering) mimics a chaperone holding that segment: every attractive term (native
Gaussian well, non-native well) between a held and a free bead is switched off by a global parameter, the repulsion
and the terms within the held segment and within the rest stay. The hold ends when the --release-on pairing has more
than half of its register pairs within 0.65 nm for --release-hold consecutive reports, or after --hold-max steps
(--release-on none: only after --hold-max steps, a timed release); the CSV gets a column hold (1 while held) and
_done.txt the release step and reason.

Units are SMOG reduced units: T in k_B T / eps, time in tau, energy in eps.

    python scripts/run_folding.py --model models/sce_H100 --start inputs/unfolded_starts/sce_s01.pdb \\
        --temperature 1.05 --steps 80000000 --seed 4001 --stop-native --stop-hold 100 --traj-every 20000 \\
        --out runs/sce_H100/s01_4001
(run from the simulations folder; add --platform CUDA on a GPU; the hold runs add
 --hold 289-307 --release-on b7-b10 --release-hold 10 --hold-max 20000000)
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_unfolding import kabsch_rmsd, read_start  # noqa: E402

NATIVE_TYPE, NN_TYPE = "contact_gaussian", "nonnative_gaussian"


def suf(prefix: Path, ext: str) -> Path:
    return prefix.parent / (prefix.name + ext)


def native_contacts(xml: Path) -> tuple[np.ndarray, np.ndarray]:
    """0-based (i, j) pairs and r0 (nm) of the native Gaussian contacts."""
    pairs, r0 = [], []
    for ct in ET.parse(xml).getroot().iter("contacts_type"):
        if ct.attrib["name"] != NATIVE_TYPE:
            continue
        for it in ct.iter("interaction"):
            pairs.append((int(it.attrib["i"]) - 1, int(it.attrib["j"]) - 1))
            r0.append(float(it.attrib["r0"]))
    if not pairs:
        raise SystemExit(f"run_md_nn: no {NATIVE_TYPE} contacts in {xml}")
    return np.array(pairs), np.array(r0)


def mispair_beads(model: Path) -> tuple[np.ndarray, np.ndarray]:
    """0-based beads of b10 (DSSP) and b11 (DSSP +- 1) of the model's system."""
    from build_model import FIRST, strands

    system = model.name.split("_")[0]
    st = strands(system)
    (a, b), (c, d) = st["b10"], st["b11"]
    return np.arange(a, b + 1) - FIRST[system], np.arange(c - 1, d + 2) - FIRST[system]


def add_hold(forces: dict, held: set[int]) -> int:
    """Make the attraction of every contact between a held and a free bead switchable by the global parameter hold
    (1 = held, attraction off). Returns the number of such contacts."""
    n = 0
    for name, f in forces.items():
        if name not in (NATIVE_TYPE, NN_TYPE):
            continue
        expr = f.getEnergyFunction()
        if name == NATIVE_TYPE:              # A*((1+a/(A*r^12))*(1-exp(..))-1): scale the well, keep the r^-12 wall
            if "(1-exp(" not in expr:
                raise SystemExit(f"run_md_nn: unexpected {name} expression {expr}")
            expr = expr.replace("(1-exp(", "(1-(1-hold*hmask)*exp(", 1)
        else:                                # pure well; the repulsion is the separate nonbonded term
            expr = f"(1-hold*hmask)*({expr})"
        f.setEnergyFunction(expr)
        f.addPerBondParameter("hmask")
        f.addGlobalParameter("hold", 1.0)
        for k in range(f.getNumBonds()):
            i, j, p = f.getBondParameters(k)
            cross = (i in held) != (j in held)
            n += cross
            f.setBondParameters(k, i, j, list(p) + [float(cross)])
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, required=True, help="prefix of <model>.gro/.top/.xml(/.nn.csv)")
    ap.add_argument("--start", type=Path, help="start structure (.pdb/.gro); default: the native .gro")
    ap.add_argument("--temperature", type=float, required=True, help="reduced units (k_B T / eps)")
    ap.add_argument("--steps", type=int, required=True, help="total steps (including any resumed part)")
    ap.add_argument("--dt", type=float, default=0.0005, help="tau; SMOG C-alpha default 0.0005")
    ap.add_argument("--gamma", type=float, default=1.0, help="Langevin collision rate, 1/tau")
    ap.add_argument("--cutoff", type=float, default=1.1, help="nonbonded cutoff, nm (OpenSMOG C-alpha default)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--report-every", type=int, default=10000)
    ap.add_argument("--traj-every", type=int, default=20000)
    ap.add_argument("--chk-every", type=int, default=2000000)
    ap.add_argument("--q-ratio", type=float, default=1.2, help="contact formed if r <= q_ratio * r0")
    ap.add_argument("--stop-q-below", type=float)
    ap.add_argument("--stop-q-above", type=float)
    ap.add_argument("--stop-native", action="store_true", help="stop once b7 is in and the edge docked (see above)")
    ap.add_argument("--stop-hold", type=int, default=50, help="consecutive reports past the threshold")
    ap.add_argument("--hold", help="residue range A-B (manuscript numbering) held from the start, see above")
    ap.add_argument("--release-on", default="b7-b10", help="pairing whose formation ends the hold, or none")
    ap.add_argument("--release-hold", type=int, default=10, help="consecutive reports with it formed")
    ap.add_argument("--hold-max", type=int, help="end the hold after this many steps in any case")
    ap.add_argument("--platform", default="CPU")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True, help="output prefix")
    args = ap.parse_args(argv)
    if args.hold and args.release_on == "none" and args.hold_max is None:
        ap.error("--release-on none needs --hold-max")

    import openmm
    import openmm.unit as u
    from openmm.app import DCDReporter, PDBFile
    from OpenSMOG import SBM

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    gro, top, xml = (suf(args.model, s) for s in (".gro", ".top", ".xml"))
    chk, csv = suf(out, ".chk"), suf(out, ".csv")

    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            sbm = SBM(name=out.name, time_step=args.dt, collision_rate=args.gamma, r_cutoff=args.cutoff,
                      temperature=args.temperature, cmm=True, pbc=False, warn=False)
            sbm.setup_openmm(platform=args.platform, integrator="langevinmiddle")
            if args.platform.upper() == "CPU":
                sbm.properties = {"Threads": str(args.threads)}
            sbm.saveFolder(str(out.parent))
            sbm.loadSystem(Grofile=str(gro), Topfile=str(top), Xmlfile=str(xml))
            if args.hold:
                from build_model import FIRST

                first = FIRST[args.model.name.split("_")[0]]
                a, b = (int(x) - first for x in args.hold.split("-"))
                n_cross = add_hold(sbm.forcesDict, set(range(a, b + 1)))
            sbm.createSimulation()
    except SystemExit:  # OpenSMOG reports errors on stdout, then exits
        print(log.getvalue()[-3000:])
        raise
    sim = sbm.simulation
    sbm.integrator.setRandomNumberSeed(args.seed)

    groups = {k: {f.getForceGroup() for n, f in sbm.forcesDict.items() if n == name}
              for k, name in (("native", NATIVE_TYPE), ("nonnative", NN_TYPE))}
    pairs, r0 = native_contacts(xml)
    nnf = suf(args.model, ".nn.csv")
    nn = np.loadtxt(nnf, delimiter=",", skiprows=1, usecols=(0, 1), ndmin=2).astype(int) - 1 \
        if nnf.exists() and nnf.stat().st_size > 0 and len(nnf.read_text().splitlines()) > 1 else np.zeros((0, 2), int)
    b10, b11 = mispair_beads(args.model)
    if args.stop_native or args.hold:
        from analyze_strands import register_pairs

        reg = register_pairs()[args.model.name.split("_")[0]]
        nat_pairs = [reg[k] for k in ("b7-b11", "b7-b10", "b5-b6", "b6-b12")]
        rel_pairs = reg[args.release_on] if args.hold and args.release_on != "none" else None
    xyz_native = np.array(sbm.Gro.getPositions().value_in_unit(u.nanometer))

    resumed = args.resume and chk.exists()
    if resumed:
        sim.loadCheckpoint(str(chk))
        step0 = sim.currentStep
        rows = csv.read_text().splitlines()
        keep = [rows[0]] + [r for r in rows[1:] if int(r.split(",")[0]) <= step0]
        csv.write_text("\n".join(keep) + "\n")
    else:
        if args.start is not None:
            sim.context.setPositions(read_start(args.start))
        sim.context.setVelocitiesToTemperature(sbm.temperature, args.seed)
        sim.currentStep = 0
        step0 = 0
        csv.write_text("step,time_tau,Q,Rg_nm,RMSD_nm,E_pot,E_native,E_nonnative,E_other,NN,m1011"
                       + (",hold" if args.hold else "") + "\n")
        meta = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        meta.update(openmm=openmm.__version__, n_atoms=len(xyz_native), n_contacts=len(pairs), n_nonnative=len(nn),
                    platform_used=sim.context.getPlatform().getName())
        if args.hold:
            meta.update(n_hold_contacts=n_cross)
        suf(out, ".json").write_text(json.dumps(meta, indent=1) + "\n")
        (out.parent / f"{out.name}_opensmog.log").write_text(log.getvalue())

    sim.reporters.append(DCDReporter(str(suf(out, ".dcd")), args.traj_every,
                                     append=resumed and suf(out, ".dcd").exists()))

    def energy(gs: set[int]) -> float:
        if not gs:
            return 0.0
        return sim.context.getState(getEnergy=True, groups=gs).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

    def observe(step: int) -> tuple[float, bool, bool]:
        st = sim.context.getState(getPositions=True, getEnergy=True)
        x = np.array(st.getPositions().value_in_unit(u.nanometer))
        e_pot = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        e_nat, e_nn = energy(groups["native"]), energy(groups["nonnative"])
        r = np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1)
        q = float(np.mean(r <= args.q_ratio * r0))
        rg = float(np.sqrt(((x - x.mean(0)) ** 2).sum(1).mean()))
        n_nn = int((np.linalg.norm(x[nn[:, 0]] - x[nn[:, 1]], axis=1) < 0.6).sum()) if len(nn) else 0
        m = float((np.linalg.norm(x[b10][:, None] - x[b11][None], axis=2).min(1) < 0.65).mean())
        native = args.stop_native and all(
            (np.linalg.norm(x[p[:, 0]] - x[p[:, 1]], axis=1) <= 0.65).mean() >= 0.5 for p in nat_pairs)
        held = bool(args.hold) and sim.context.getParameter("hold") > 0.5
        rel = held and rel_pairs is not None and (
            np.linalg.norm(x[rel_pairs[:, 0]] - x[rel_pairs[:, 1]], axis=1) <= 0.65).mean() > 0.5
        with csv.open("a") as fh:
            fh.write(f"{step},{step * args.dt:.3f},{q:.4f},{rg:.4f},{kabsch_rmsd(x, xyz_native):.4f},"
                     f"{e_pot:.3f},{e_nat:.3f},{e_nn:.3f},{e_pot - e_nat - e_nn:.3f},{n_nn},{m:.2f}"
                     + (f",{int(held)}" if args.hold else "") + "\n")
        return q, native, rel

    if step0 == 0:
        observe(0)
    hold, t_wall, stop = 0, time.time(), "steps"
    n_rel, release = 0, ""
    step = step0
    while step < args.steps:
        n = min(args.report_every, args.steps - step)
        sim.step(n)
        step += n
        q, native, rel = observe(step)
        if args.hold and sim.context.getParameter("hold") > 0.5:
            native = False                     # the native state counts only after the release
            n_rel = n_rel + 1 if rel else 0
            timeout = args.hold_max is not None and step >= args.hold_max
            if n_rel >= args.release_hold or timeout:
                sim.context.setParameter("hold", 0.0)
                release = f"released at step {step} ({args.release_on + ' formed' if not timeout else 'hold-max'})"
        past = ((args.stop_q_below is not None and q < args.stop_q_below)
                or (args.stop_q_above is not None and q > args.stop_q_above) or native)
        hold = hold + 1 if past else 0
        if step % args.chk_every == 0:
            sim.saveCheckpoint(str(chk))
        if hold >= args.stop_hold:
            stop = f"{'native state' if native else 'Q past threshold'} for {hold} reports"
            break

    sim.saveCheckpoint(str(chk))
    st = sim.context.getState(getPositions=True)
    with (out.parent / f"{out.name}_final.pdb").open("w") as fh:
        PDBFile.writeFile(sim.topology, st.getPositions(), fh)
    rate = (step - step0) / max(time.time() - t_wall, 1e-9)
    print(f"{out}: stopped at step {step} ({stop}); {rate:,.0f} steps/s")
    if args.hold and not release:
        release = "never released" if sim.context.getParameter("hold") > 0.5 else "released before a resume"
    with (out.parent / f"{out.name}_done.txt").open("a") as fh:
        fh.write(f"step {step} time_tau {step * args.dt:.1f} stop '{stop}' steps_per_s {rate:.0f}"
                 + (f" {release}" if args.hold else "") + "\n")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
