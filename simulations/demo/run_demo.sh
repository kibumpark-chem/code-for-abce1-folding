#!/bin/bash
# Demo of the simulation code (about 1 min on a CPU). With the environment of environment.yml active, from the
# repository root (bash run_demo.sh runs both demos):
#     bash simulations/demo/run_demo.sh
# Five steps, each checked against the expected output (demo/expected/ and the shipped results/):
#   1. build the four models of the paper (Rli1 and PaABCE1; hydrophobic H100 and lambda 0 L000) -> models/;
#      checksums must equal demo/expected/model_checksums.txt
#   2. short CPU runs (2 x 10^4 steps) of the unfolding runner and of the folding runner without and with the
#      b11-b12 hold; the starting row of each (Q, Rg, RMSD, energies) must equal demo/expected/md_step0.csv.
#      The rest of a run is not compared: the Langevin noise is not set by --seed (see README.md), as in the paper.
#   3. the strand analysis on two of the paper's trajectories (demo/examples: an Rli1 run that ends half zipped, a
#      PaABCE1 run that folds); the per-frame tables and the per-run results must equal the shipped ones
#   4. the whole analysis rerun from the shipped per-frame tables (runs/*/*_frames.csv.gz): fold, episodes, T scan,
#      hold comparison, control job lists and pairing order must equal the shipped results/ and joblists/
#   5. the numbers quoted in the text (paper_numbers.py), from the tables of step 4: the printout must equal
#      demo/expected/paper_numbers.txt and paper_numbers.json the shipped results/paper_numbers.json
# Outputs go to demo/work/ (deleted at the start of every run) and models/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
W=demo/work
rm -rf "$W"
mkdir -p "$W"
export PYTHONWARNINGS=ignore
ok=0; bad=0
check() {  # check <description> <command...>: the command must succeed
  local what=$1; shift
  if "$@"; then echo "  PASS  $what"; ok=$((ok + 1)); else echo "  FAIL  $what"; bad=$((bad + 1)); fi
}
t0=$(date +%s)

echo "1. models"
for s in sce pab; do
  $PY scripts/build_model.py --system $s --pairs hyd --lam 1.0 > "$W/build_${s}_H100.log"
  $PY scripts/build_model.py --system $s --lam 0 > "$W/build_${s}_L000.log"
done
$PY - > "$W/model_checksums.txt" <<'EOF'
import hashlib, pathlib
for f in sorted(pathlib.Path("models").glob("*_[HL][01]00.*")):
    print(hashlib.sha256(f.read_bytes()).hexdigest(), f.name)
EOF
check "models/ equal demo/expected/model_checksums.txt" diff -q demo/expected/model_checksums.txt "$W/model_checksums.txt"

echo "2. short MD runs (CPU)"
COMMON="--steps 20000 --report-every 1000 --traj-every 2000 --platform CPU --threads 1"
$PY scripts/run_unfolding.py --model inputs/smog2/sce_nbd1_CA --temperature 1.60 --seed 101 --stop-q-below 0.15 \
    --stop-hold 100 $COMMON --out "$W/md/sce_unfold" > "$W/md_unfold.log"
$PY scripts/run_folding.py --model models/sce_H100 --start inputs/unfolded_starts/sce_s01.pdb --temperature 1.05 \
    --seed 4001 --stop-native --stop-hold 100 $COMMON --out "$W/md/sce_H100" > "$W/md_fold.log"
$PY scripts/run_folding.py --model models/sce_H100 --start inputs/unfolded_starts/sce_s01.pdb --temperature 1.05 \
    --seed 4001 --stop-native --stop-hold 100 --hold 289-307 --release-on b7-b10 --release-hold 10 \
    --hold-max 20000000 $COMMON --out "$W/md/sce_H100_hold" > "$W/md_hold.log"
for r in sce_unfold sce_H100 sce_H100_hold; do
  echo "$r,$(sed -n 2p "$W/md/$r.csv")"
done > "$W/md_step0.csv"
check "starting rows equal demo/expected/md_step0.csv" diff -q demo/expected/md_step0.csv "$W/md_step0.csv"
check "all three runs reached 20000 steps" $PY -c "
import sys
sys.exit(any(int(open('$W/md/' + r + '.csv').read().split()[-1].split(',')[0]) != 20000
             for r in ('sce_unfold', 'sce_H100', 'sce_H100_hold')))"

echo "3. strand analysis of two of the paper's trajectories"
cp -r demo/examples "$W/examples"
RUNS=$W/examples RESULTS=$W/examples_results $PY scripts/analyze_strands.py frames --procs 2 > "$W/frames.log"
RUNS=$W/examples RESULTS=$W/examples_results $PY scripts/analyze_strands.py fold > "$W/fold.log"
check "per-frame tables and per-run results equal the shipped ones" $PY - "$W" <<'EOF'
import sys
from pathlib import Path
import pandas as pd
W = Path(sys.argv[1])
ref = pd.read_csv("results/fold_runs.csv").set_index("run")
got = pd.read_csv(W / "examples_results/fold_runs.csv")
keys = [r.replace(f"{W}/examples/", "runs/") for r in got.run]
same = True
try:
    pd.testing.assert_frame_equal(got.drop(columns="run"), ref.loc[keys].reset_index(drop=True), check_dtype=False)
except AssertionError as e:
    print(e)
    same = False
for r, key in zip(got.itertuples(), keys):
    same &= pd.read_csv(f"{key}_frames.csv.gz").equals(pd.read_csv(f"{r.run}_frames.csv.gz"))
    print(f"        {r.system} seed {r.seed}: end state {r.end_state}, native (stop rule) "
          f"{'at %.0f tau' % r.t_N_stop if r.reached_N_stop else 'not reached in %.0f tau' % r.length_tau}, "
          f"time half zipped before N {r.t_half_before_N:.0f} tau")
sys.exit(not same)
EOF

echo "4. the analysis rerun from the shipped per-frame tables"
RE=$W/reanalysis
mkdir -p "$RE/results" "$RE/joblists"
for d in runs inputs models; do ln -s "$PWD/$d" "$RE/$d"; done   # read only
cp results/register_pairs.csv "$RE/results/"   # made from the trajectories (register_pairs.py); paper_numbers.py reads it
cp joblists/*_H100_hold.txt "$RE/joblists/"    # make_controls.py reads them
SMOG_ROOT=$RE $PY scripts/analyze_strands.py fold > /dev/null
SMOG_ROOT=$RE $PY scripts/analyze_strands.py episodes > /dev/null
SMOG_ROOT=$RE $PY scripts/analyze_strands.py tscan > /dev/null
SMOG_ROOT=$RE $PY scripts/hold_compare.py > "$W/hold_compare.log"
SMOG_ROOT=$RE $PY scripts/make_controls.py > /dev/null
SMOG_ROOT=$RE $PY scripts/pairing_order.py > /dev/null
n=0; total=0
for f in results/*.csv joblists/*_controls.txt; do
  [[ $f == results/register_pairs.csv ]] && continue
  total=$((total + 1))
  if cmp -s "$f" "$RE/$f"; then n=$((n + 1)); else echo "        differs: $f"; fi
done
check "$n of $total regenerated tables equal the shipped ones" test "$n" -eq "$total"
$PY - "$RE" <<'EOF'
import sys
import pandas as pd
c = pd.read_csv(f"{sys.argv[1]}/results/hold_compare.csv")
print("        folded / 30 runs:")
for s, name in (("sce", "Rli1"), ("pab", "PaABCE1")):
    g = c[c.system == s].set_index("cond")
    print(f"          {name:8s}" + "  ".join(f"{k} {g.folded[k]}" for k in g.index))
EOF

echo "5. the numbers quoted in the text, from the regenerated tables"
SMOG_ROOT=$RE $PY scripts/paper_numbers.py > "$W/paper_numbers.txt"
check "printout equals demo/expected/paper_numbers.txt" diff -q demo/expected/paper_numbers.txt "$W/paper_numbers.txt"
check "paper_numbers.json equals the shipped results/paper_numbers.json" \
      cmp -s results/paper_numbers.json "$RE/results/paper_numbers.json"
grep -E "^(no hold, folded|λ0 log-rank)" "$W/paper_numbers.txt" | sed "s/^/        /"

echo "demo: $ok passed, $bad failed, $(( $(date +%s) - t0 )) s"
exit $bad
