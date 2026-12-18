#!/usr/bin/env python
"""Constant-temperature Langevin MD of a SMOG 2 model with OpenSMOG (OpenMM).

Source: scripts/run_md.py of the lab project, copied unchanged except for this docstring. In the paper it made the
unfolded starting structures: 10 runs per protein of the default SMOG 2 C-alpha (10-12) model at T 1.60 from the
native, stopped once Q < 0.15 for 500 tau (joblists/unfolding_*.txt); its kabsch_rmsd and read_start are also used by
run_folding.py.

One trajectory per call. The force field is the SMOG 2 ``-OpenSMOG`` model
(.gro/.top/.xml, inputs/smog2/<system>_nbd1_CA.*, built by build_smog2_base.sh); the run can start from the
native (.gro) or from any structure with the same atoms (--start, .pdb/.gro).

Every --report-every steps one row goes to <out>.csv: Q (fraction of native
contacts with r <= --q-ratio * r0), Rg, C-alpha RMSD to the native, and the
potential energy split into contact and non-contact terms. Frames go to
<out>.dcd every --traj-every steps; the last frame to <out>_final.pdb.

Units are SMOG reduced units: T in k_B T / eps (OpenSMOG converts to kelvin
internally), time in tau (OpenMM labels it ps), energy in eps (labelled kJ/mol).

--stop-q-below / --stop-q-above end the run early once Q has stayed past the
threshold for --stop-hold consecutive reports (used to stop high-T unfolding
once the chain is unfolded). --resume continues from <out>.chk.

    python scripts/run_unfolding.py --model inputs/smog2/sce_nbd1_CA --temperature 1.60 --steps 10000000 \\
        --seed 101 --stop-q-below 0.15 --stop-hold 100 --traj-every 50000 --out runs/unfolding/sce_s01
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def native_contacts(xml: Path) -> tuple[np.ndarray, np.ndarray]:
    """0-based (i, j) pairs and native distances r0 (nm) of the 10-12 contacts.

    For V = eps [5 (r0/r)^12 - 6 (r0/r)^10], SMOG writes A = 5 eps r0^12 and
    B = 6 eps r0^10, so r0 = sqrt(6A / 5B).
    """
    pairs, r0 = [], []
    for ctype in ET.parse(xml).getroot().iter("contacts_type"):
        expr = ctype.find("expression").attrib["expr"].replace(" ", "")
        if expr != "A/r^12-B/r^10":
            raise SystemExit(f"run_md: unexpected contact form {expr!r} in {xml}")
        for it in ctype.iter("interaction"):
            pairs.append((int(it.attrib["i"]) - 1, int(it.attrib["j"]) - 1))
            r0.append(np.sqrt(6.0 * float(it.attrib["A"]) / (5.0 * float(it.attrib["B"]))))
    return np.array(pairs), np.array(r0)


def kabsch_rmsd(x: np.ndarray, ref: np.ndarray) -> float:
    a, b = x - x.mean(0), ref - ref.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d
    return float(np.sqrt(max((a ** 2).sum() + (b ** 2).sum() - 2.0 * s.sum(), 0.0) / len(x)))


def read_start(path: Path):
    from openmm.app import GromacsGroFile, PDBFile

    if path.suffix == ".gro":
        return GromacsGroFile(str(path)).getPositions()
    return PDBFile(str(path)).getPositions()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, required=True, help="prefix of <model>.gro/.top/.xml")
    ap.add_argument("--start", type=Path, help="start structure (.pdb/.gro); default: the native .gro")
    ap.add_argument("--temperature", type=float, required=True, help="reduced units (k_B T / eps)")
    ap.add_argument("--steps", type=int, required=True, help="total steps (including any resumed part)")
    ap.add_argument("--dt", type=float, default=0.0005, help="tau; SMOG C-alpha default 0.0005")
    ap.add_argument("--gamma", type=float, default=1.0, help="Langevin collision rate, 1/tau")
    ap.add_argument("--cutoff", type=float, default=1.1, help="nonbonded cutoff, nm (OpenSMOG C-alpha default)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--report-every", type=int, default=10000)
    ap.add_argument("--traj-every", type=int, default=100000)
    ap.add_argument("--chk-every", type=int, default=2000000)
    ap.add_argument("--q-ratio", type=float, default=1.2, help="contact formed if r <= q_ratio * r0")
    ap.add_argument("--stop-q-below", type=float)
    ap.add_argument("--stop-q-above", type=float)
    ap.add_argument("--stop-hold", type=int, default=50, help="consecutive reports past the threshold")
    ap.add_argument("--platform", default="CPU")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True, help="output prefix")
    args = ap.parse_args(argv)

    import openmm
    import openmm.unit as u
    from openmm.app import DCDReporter, PDBFile
    from OpenSMOG import SBM

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    gro, top, xml = (args.model.with_suffix(s) for s in (".gro", ".top", ".xml"))
    chk, csv = out.with_suffix(".chk"), out.with_suffix(".csv")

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
            sbm.createSimulation()
    except SystemExit:  # OpenSMOG reports errors on stdout, then exits
        print(log.getvalue()[-3000:])
        raise
    sim = sbm.simulation
    sbm.integrator.setRandomNumberSeed(args.seed)

    contact_groups = {f.getForceGroup() for n, f in sbm.forcesDict.items() if n.startswith("contact")}
    pairs, r0 = native_contacts(xml)
    xyz_native = np.array(sbm.Gro.getPositions().value_in_unit(u.nanometer))

    resumed = args.resume and chk.exists()
    if resumed:
        sim.loadCheckpoint(str(chk))
        step0 = sim.currentStep
        # drop csv rows written after the checkpoint so the series stays continuous
        rows = csv.read_text().splitlines()
        keep = [rows[0]] + [r for r in rows[1:] if int(r.split(",")[0]) <= step0]
        csv.write_text("\n".join(keep) + "\n")
    else:
        if args.start is not None:
            sim.context.setPositions(read_start(args.start))
        sim.context.setVelocitiesToTemperature(sbm.temperature, args.seed)
        sim.currentStep = 0
        step0 = 0
        csv.write_text("step,time_tau,Q,Rg_nm,RMSD_nm,E_pot,E_contact,E_other\n")
        meta = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        meta.update(openmm=openmm.__version__, n_atoms=len(xyz_native), n_contacts=len(pairs),
                    platform_used=sim.context.getPlatform().getName())
        out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
        (out.parent / f"{out.name}_opensmog.log").write_text(log.getvalue())

    sim.reporters.append(DCDReporter(str(out.with_suffix(".dcd")), args.traj_every,
                                     append=resumed and out.with_suffix(".dcd").exists()))

    def observe(step: int) -> float:
        st = sim.context.getState(getPositions=True, getEnergy=True)
        x = np.array(st.getPositions().value_in_unit(u.nanometer))
        e_pot = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        e_con = sim.context.getState(getEnergy=True, groups=contact_groups) \
            .getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        r = np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1)
        q = float(np.mean(r <= args.q_ratio * r0))
        rg = float(np.sqrt(((x - x.mean(0)) ** 2).sum(1).mean()))
        with csv.open("a") as fh:
            fh.write(f"{step},{step * args.dt:.3f},{q:.4f},{rg:.4f},{kabsch_rmsd(x, xyz_native):.4f},"
                     f"{e_pot:.3f},{e_con:.3f},{e_pot - e_con:.3f}\n")
        return q

    if step0 == 0:
        observe(0)
    hold, t_wall, stop = 0, time.time(), "steps"
    step = step0
    while step < args.steps:
        n = min(args.report_every, args.steps - step)
        sim.step(n)
        step += n
        q = observe(step)
        past = ((args.stop_q_below is not None and q < args.stop_q_below)
                or (args.stop_q_above is not None and q > args.stop_q_above))
        hold = hold + 1 if past else 0
        if step % args.chk_every == 0:
            sim.saveCheckpoint(str(chk))
        if hold >= args.stop_hold:
            stop = f"Q past threshold for {hold} reports"
            break

    sim.saveCheckpoint(str(chk))
    st = sim.context.getState(getPositions=True)
    with out.with_name(f"{out.name}_final.pdb").open("w") as fh:
        PDBFile.writeFile(sim.topology, st.getPositions(), fh)
    rate = (step - step0) / max(time.time() - t_wall, 1e-9)
    print(f"{out}: stopped at step {step} ({stop}); {rate:,.0f} steps/s")
    with out.with_name(f"{out.name}_done.txt").open("a") as fh:
        fh.write(f"step {step} time_tau {step * args.dt:.1f} stop '{stop}' steps_per_s {rate:.0f}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
