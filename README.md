# ABCE1 NBD1 folding: structure-based simulations and genome-wide analysis

Code and processed data for the computational analyses in the paper
*A conserved chaperone dedicated to folding a ribosome-recycling ATPase*. Two parts share one conda environment:

- **`simulations/`** (Methods: Structure-based simulations): folding simulations of NBD1 of yeast Rli1 and
  *Pyrococcus abyssi* ABCE1 (PaABCE1) in a structure-based model with non-native hydrophobic attraction, with and
  without a hold on the β11–β12 hairpin; their analysis; the numbers quoted in the text.
- **`bioinformatics/`** (Methods: Bioinformatics): the Miyazawa–Jernigan (MJ) energy margin between the native β7–β10
  and the non-native β10–β11 strand pairing in ABCE1 of 2,952 archaeal and eukaryotic reference proteomes, by Ctr86
  status.

The simulation trajectories are at Zenodo (https://doi.org/10.5281/zenodo.25430274). The plotting code is not included.

## Contents

```
environment.yml      the conda environment (environment.linux-64.lock.txt: the exact tested installation)
run_demo.sh          runs both demos
simulations/
  scripts/           model building, simulation, analysis
  inputs/            NBD1 structures, SMOG 2 base models, unfolded starting structures, strand pairings, MJ energies
  joblists/          the job lists that made the paper's runs, one run per line
  runs/              one folder per condition; per run: settings, how it ended, last structure, per-frame analysis
  results/           the analysis tables and the numbers quoted in the text
  demo/              demo script, two of the paper's trajectories, expected output
  models/            made by build_model.py (not shipped)
bioinformatics/
  scripts/           download, Ctr86 check, alignment and margins, statistics
  data/              the UniProt snapshot used for the paper (release 2026_03), intermediate files and results
  demo/              demo script, expected output
```

## 1. System requirements

**Operating system.** Tested on Linux (Rocky Linux 8.10, x86-64) with conda 25.3.1 (Miniforge3). macOS is not
tested: the environment solves for Intel Macs, and Apple-silicon Macs can use the Intel build
(`CONDA_SUBDIR=osx-64 conda env create -f environment.yml`). Windows: use WSL 2 (not tested).

**Software**, pinned in `environment.yml` (conda-forge and bioconda). SMOG 2.4.5 is needed only to rebuild
`simulations/inputs/smog2` with `scripts/build_smog2_base.sh` (optional).

| package | version | used by |
|---|---|---|
| Python | 3.10 (tested 3.10.22) | both |
| numpy, pandas, scipy | 2.2.6, 2.3.3, 1.15.2 | both |
| OpenMM, OpenSMOG, mdtraj | 8.3.1, 1.2, 1.10.3 | simulations |
| statsmodels | 0.14.5 | bioinformatics |
| MAFFT, MMseqs2, DIAMOND | 7.525, 18-8cc5c, 2.1.13 | bioinformatics |

**Hardware.** No non-standard hardware. The demos need a standard desktop CPU, 1 GB of memory and 2 GB of disk. The
paper's simulations ran on NVIDIA A100 GPUs (MIG slices, up to 16 runs each under CUDA MPS) at a median of 5,800
steps/s per run: about 4 h for a run of the maximum length (8 × 10⁷ steps), and most runs stop well before. One CPU
core makes about 2,400 steps/s (about 9 h for such a run).

## 2. Installation guide

```
conda env create -f environment.yml
conda activate abce1-folding
```

**Install time:** 1–4 min, downloads included (measured: 40 s with `mamba env create`, 4 min with `conda env create`).

## 3. Demo

```
bash run_demo.sh            # both demos; every check prints PASS or FAIL
bash run_demo.sh --full     # the bioinformatics demo also reruns the alignment QC, margins and clusters: 1.5 min more
```

| demo | what it does | expected output | time |
|---|---|---|---|
| `simulations/demo/run_demo.sh` | builds the models; short MD runs without and with the hold; analyses two of the paper's trajectories (`demo/examples`); reruns the analysis of all runs from the shipped per-frame tables; recomputes the numbers quoted in the text | `simulations/demo/expected/demo_output.txt`: 7 PASS | 40 s |
| `bioinformatics/demo/run_demo.sh` | recomputes every statistic from the UniProt snapshot | `bioinformatics/demo/expected/demo_output.txt`: 7 PASS (`--full`: 10) | 30 s |

Each check compares the demo's output with the expected output (`demo/expected/` or the shipped tables). The times were
measured on one compute node (Intel Xeon Platinum 8480CL, 4 cores); a desktop computer should take about as long.
Bioinformatics numbers must agree to 10⁻⁹ (relative), because the mixed-model results vary in the last digits with the
BLAS library; everything else must be identical.

## 4. Instructions for use

Run the commands of each part from its folder, `simulations/` or `bioinformatics/`, with `abce1-folding` active.

### Simulations (`simulations/`)

#### Model and protocol

|  | Rli1 (`sce`) | PaABCE1 (`pab`) |
|---|---|---|
| NBD1 residues, one Cα bead each | 78–307 (230 beads) | 78–300 (223 beads) |
| non-native wells, λ 1 (model `H100`) | 4,450 | 4,793 |
| held segment: β11–β12 hairpin; helix α10 (control) | 289–307; 204–222 | 282–300; 194–212 |

- **Model** (`build_model.py`): the SMOG 2.4.5 Cα model of the AlphaFold structure (AF-Q03195-F1, AF-Q9UZA4-F1), with
  shadow-map native contacts as Gaussian wells (σ 0.05 nm), each as deep as the MJ energy of its two residues (AAindex
  MIYS960101), normalised to a mean of 1 ε. Model `H100` (λ 1) adds the well
  `−λ e_MJ(i, j) / ⟨e_MJ⟩ · exp(−(r − 0.5 nm)² / (2 · (0.05 nm)²))` between every two hydrophobic residues
  (A V L I M F W Y) at least four apart, except native pairs with r0 ≤ 0.75 nm. Model `L000` (λ 0) has none.
- **Dynamics** (`run_folding.py`): OpenSMOG 1.2 and OpenMM 8.3.1, LangevinMiddle integrator, time step 0.0005 τ,
  friction 1 τ⁻¹, T 1.05, in reduced units; no solvent, non-periodic, non-bonded cutoff 1.1 nm, centre-of-mass motion
  removed. Q, Rg, RMSD and energies are written every 5 τ, a frame every 10 τ.
- **Starts:** 10 unfolded structures per protein (`run_unfolding.py`: the 10-12 model at T 1.60, stopped at
  Q < 0.15), 3 seeds each.
- **Native state and stop:** β7–β10, β7–β11, β5–β6 and β6–β12 each have at least half of their register pairs at
  Cα–Cα ≤ 0.65 nm, after any hold is released. A run stops once the native state has lasted 500 τ
  (`--stop-native --stop-hold 100`), or at 4 × 10⁴ τ (8 × 10⁷ steps). The paper's folded runs and folding times are
  this stop rule (`reached_N_stop`, `t_N_stop` in `results/fold_runs.csv`).
- **Hold** (`--hold`): every attraction between the held segment and the rest of the chain is switched off (the
  repulsion stays) until β7–β10 has been formed (more than half of its register pairs within 0.65 nm) for 50 τ, or for
  10⁴ τ at most (`--release-on b7-b10 --release-hold 10 --hold-max 20000000`). The two controls
  (`make_controls.py`): **timed release**, the hairpin released at the release time of a hold run from another start
  (`--release-on none --hold-max <steps>`); **α10 hold**, helix α10 and the α10–α11 loop held instead of the hairpin.
- **Analysis** (`analyze_strands.py`): in each frame, a native pairing is formed when more than half of its register
  pairs are within 0.65 nm, and β10 is mispaired on β11 when m ≥ 0.6. Each frame gets a macrostate (N, core, Xn, X,
  half, b7b11, b7b10, U or C); visits to core or N shorter than 50 τ take the previous one. Per run: end state
  (commonest macrostate of the last 1000 τ), time half zipped or mispaired; per condition: Kaplan–Meier medians. This
  "more than half" is stricter than the stop rule's "at least half"; in the last 500 τ of the folded runs, all four
  native pairings meet it in a median of 98 % of the frames.

#### Runs and results

Each condition has a folder in `runs/` and a job list in `joblists/`:

| condition | runs | job list |
|---|---|---|
| `sce_H100`, `pab_H100` | λ 1, no hold; 30 runs each (10 starts × 3 seeds) | `sce_H100.txt`, `pab_H100.txt` |
| `sce_H100_hold`, `pab_H100_hold` | λ 1, hairpin held until β7–β10 forms | `*_H100_hold.txt` |
| `*_H100_timed`, `*_H100_holdA10` | the timed-release and α10-hold controls | `*_H100_controls.txt` |
| `sce_L000`, `pab_L000` | λ 0, no hold | `*_L000.txt` |
| `temperature_scan` | λ 1 from the native state, T 1.15–1.45 | `temperature_scan_*.txt` |
| `unfolding` | 10-12 model at T 1.60, which made `inputs/unfolded_starts` | `unfolding_*.txt` |

A folding run is named `sNN_seed` (unfolded start NN, seed). Its files are `<run>.json` (settings; in λ 0 runs,
`n_nonnative` counts the pairs listed in the model's `.nn.csv`, which λ 0 leaves out), `<run>_done.txt` (last step,
stop reason, release), `<run>_final.pdb` (last structure) and `<run>_frames.csv.gz` (Q and strand pairings of every
frame). Its trajectory (`<run>.dcd`) and time series (`<run>.csv`) are at Zenodo. `results/` holds the tables of the
analysis (step 5 of *Running the paper's simulations*).

#### Running the paper's simulations

Each line of a job list is one run: output prefix, T, seed, start, maximum steps, then flags of `run_folding.py`
(`--help` lists them); the comment lines give the settings. Run a list with
`NPROC=<n> PLATFORM=CPU|CUDA scripts/run_batch_local.sh <list>`, or on Slurm GPUs with
`sbatch --export=ALL,JOBLIST=<list>,PY=$(which python) scripts/run_batch_gpu.sbatch` (on another cluster, change the
partition and time in its `#SBATCH` lines). Both skip finished runs (`<run>_done.txt`) and resume the others from their
last checkpoint (every 2 × 10⁶ steps). Every shipped run is finished: to rerun them, first `mv runs runs_paper`, and
`cp -r results results_paper` to compare with the paper's tables, which step 5 overwrites. The steps, in order:

1. **Models:**
   ```
   for s in sce pab; do python scripts/build_model.py --system $s --pairs hyd --lam 1.0; python scripts/build_model.py --system $s --lam 0; done
   ```
2. **Unfolded starts** (shipped; optional): `unfolding_{sce,pab}.txt`, with `RUNNER=scripts/run_unfolding.py`.
3. **Temperature scan:** `temperature_scan_{sce,pab}.txt`.
4. **Folding:** `{sce,pab}_H100.txt`, `{sce,pab}_H100_hold.txt` and `{sce,pab}_L000.txt` (from `make_joblist.py`).
   Then the controls: once step 5 has run up to `hold_compare.py`, `python scripts/make_controls.py` writes
   `{sce,pab}_H100_controls.txt` from the hold runs' release times.
5. **Analysis**, into `results/`; on its own, it reanalyses the shipped runs (a few minutes; under a minute from the
   shipped per-frame tables):
   ```
   python scripts/analyze_strands.py frames    # each run's per-frame table (needs the trajectories)
   python scripts/analyze_strands.py fold      # fold_runs.csv (per run: folded, time, end state), fold_summary.csv
   python scripts/analyze_strands.py episodes  # episodes.csv: mispaired episodes before folding, per condition
   python scripts/analyze_strands.py tscan     # tscan_summary.csv
   python scripts/hold_compare.py              # hold_runs.csv, nohold_runs.csv, hold_compare.csv, hold_routes.csv
   python scripts/pairing_order.py             # pairing_order_runs.csv, pairing_order_avg.csv
   python scripts/register_pairs.py            # register_pairs.csv: β7–β10 register in Rli1 (needs the trajectories)
   python scripts/paper_numbers.py             # paper_numbers.json: the numbers quoted in the text
   ```

Demo step 2 repeats the first runs of `joblists/sce_H100.txt` and `sce_H100_hold.txt` for 2 × 10⁴ steps on the CPU.

### Bioinformatics (`bioinformatics/`)

#### Pipeline (`scripts/`, in this order)

1. **`fetch.py`** downloads from UniProt (REST) the reference proteomes of Eukaryota and Archaea (with BUSCO and
   lineage), their InterPro IPR013283 (ABCE1) entries and every IPR051374 (Ctr86) entry in reference proteomes. The
   NCBI taxonomy dump gives the ranks.
2. **`verify_ctr86.py`** searches the 125 eukaryotic proteomes that have ABCE1, no IPR051374 entry and BUSCO ≥ 90 % for
   Ctr86 (DIAMOND ultra-sensitive against all IPR051374 sequences, each hit checked back against the human, yeast and
   *Arabidopsis* proteomes); none was found. **`ctr86_positive_control.py`**: with a proteome's own Ctr86 left out of
   the database, the search finds it in 11 of 12 proteomes.
3. **`prepare.py`** builds one ABCE1 sequence per proteome, with its margin:
   - groups: archaea; eukaryotes with Ctr86; eukaryotes without it (BUSCO ≥ 90 % and none found); undetermined, left
     out;
   - sequences: non-fragment ABCE1 of 500–700 residues, added to a MAFFT L-INS-i seed alignment with
     `--add --keeplength` (Rli1 numbering), kept if β7 (105–110), β10 (273–277) and β11 (290–297) have no gap or
     insertion within ± 2 residues and NBD1 is at least 25 % identical to Rli1;
   - margin: ΔE = mean MJ energy of all β10 × β11 residue pairs minus that of all β7 × β10 pairs (RT; > 0: the native
     pairing is the more favourable), also for 729 strand definitions (each strand end moved by −1, 0 or +1);
   - MMseqs2 clusters at 90, 70 and 50 % identity.
4. **`stats.py`** compares the groups per proteome, 90 % cluster and genus: Mann–Whitney tests and Hodges–Lehmann
   shifts, a hierarchical bootstrap over orders, then genera (10,000 draws), a mixed model with phylum, class and order
   effects, robustness checks, and lineage-wide Ctr86 losses.

**Result** (genus medians): archaea +0.43, eukaryotes with Ctr86 −0.05; difference 0.485 (95 % interval 0.30–0.63).
Of the 2,952 proteomes whose ABCE1 passed the QC (572 archaea, 2,109 eukaryotes with Ctr86, 87 without it and 184
undetermined), the paper compares archaea with eukaryotes with Ctr86: 2,681 proteomes, in 165 and 1,202 genera.

#### Data (`data/`)

The snapshot of UniProt release 2026_03 (downloaded 2026-11-02) and the files made from it, enough to rerun
`prepare.py` (without MAFFT) and `stats.py`: `raw/` holds the `fetch.py` output and the NCBI taxonomy cut to the 10,337
taxa used (`make_taxdump_subset.py`); `out/` holds the Ctr86 checks, the alignments, the `prepare.py` output
(`margin_proteomes.tsv`, `margin_shifts*`) and the `stats.py` output (`margin_summary.json` and
`margin_{units,shift_contrasts,components,stats,robustness,losses}.tsv`). The proteome FASTA files (0.6 GB) are not
included; `verify_ctr86.py` downloads them again.

#### Running the analysis

On the snapshot, `bash demo/run_demo.sh --full` reruns `prepare.py` and `stats.py` in a copy with its `.gz` files
unpacked, as the scripts read them (`demo/work/data`), and compares their output with `data/out`; `prepare.py` reruns
MAFFT only when the alignment is missing. From a new UniProt download:

```
python -I scripts/fetch.py new/raw
mkdir -p new/raw/taxdump && curl -L https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz | tar -xz -C new/raw/taxdump
python -I scripts/verify_ctr86.py new                   # network and DIAMOND; about 10 min with 12 threads
python -I scripts/ctr86_positive_control.py new
python -I scripts/prepare.py new ../simulations/inputs/aaindex3_MIYS960101.txt    # with MAFFT: about 10 min with 12 threads
python -I scripts/stats.py new
```

A newer UniProt release gives somewhat different proteome sets and numbers (release 2026_04: 4,286 proteomes and
5,579 ABCE1 entries, against 4,162 and 5,536); the paper's numbers come from the snapshot.

## Notes

- **Random seeds.** `--seed` sets the initial velocities but not the Langevin noise: `run_folding.py` and
  `run_unfolding.py` call `setRandomNumberSeed` after the simulation context exists, so OpenMM draws a new noise seed
  for every run. The code is kept as it was used for the paper. A rerun is therefore a new, statistically equivalent
  trajectory, while the analysis of the paper's trajectories reproduces exactly (demo steps 3–4). Calling
  `setRandomNumberSeed` before `sbm.createSimulation()` makes reruns bit-reproducible on one platform (checked).
- **Trajectories.** The 300 folding trajectories (DCD, about 650 MB) and their time series are at Zenodo
  (https://doi.org/10.5281/zenodo.25430274), in one archive: `tar -xf trajectories.tar -C simulations` puts each next
  to its run record in `simulations/runs/<condition>/`. Only `analyze_strands.py frames` and `register_pairs.py` need
  them.

## Acknowledgements

Claude (Anthropic), an AI assistant, helped organize, document and test the code in this repository.

## License

MIT (see `LICENSE`), a license approved by the Open Source Initiative. The NBD1 structures, cut from the AlphaFold DB
models AF-Q03195-F1 and AF-Q9UZA4-F1, and the UniProt entries (release 2026_03) keep their licence, CC BY 4.0.
