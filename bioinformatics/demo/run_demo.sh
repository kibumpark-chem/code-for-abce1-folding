#!/bin/bash
# Demo of the genome-wide MJ-margin analysis. With the environment of environment.yml active, from the repository root
# (bash run_demo.sh runs both demos):
#     bash bioinformatics/demo/run_demo.sh          stats.py on the shipped snapshot (about 30 s)
#     bash bioinformatics/demo/run_demo.sh --full   also prepare.py first (needs MMseqs2; MAFFT is not rerun, the shipped
#                                                   alignment is used), about 2 min with 4 threads
# The snapshot (data/) is copied to demo/work/ and its .gz files unpacked there; the outputs of prepare.py and
# stats.py must equal the tables shipped in data/out.
# Floating-point columns of the stats.py tables are compared to 1e-9 (relative); everything else must be identical.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
W=demo/work
rm -rf "$W"
mkdir -p "$W"
cp -r data "$W/data"
find "$W/data" -name "*.gz" -exec gunzip {} \;
ok=0; bad=0
check() {
  local what=$1; shift
  if "$@"; then echo "  PASS  $what"; ok=$((ok + 1)); else echo "  FAIL  $what"; bad=$((bad + 1)); fi
}
# same_table A B: identical files, or tables whose text cells are identical and whose numbers agree to 1e-9
# (relative). The mixed-model columns of margin_stats.tsv vary in the last digits with the BLAS library.
same_table() {
  cmp -s "$1" "$2" || $PY -I - "$1" "$2" <<'PYEOF'
import sys
import numpy as np
import pandas as pd
a, b = (pd.read_csv(f, sep="\t" if f.endswith(".tsv") else ",") for f in sys.argv[1:3])
ok = list(a.columns) == list(b.columns) and a.shape == b.shape
for c in a.columns if ok else []:
    if pd.api.types.is_float_dtype(a[c]) and pd.api.types.is_float_dtype(b[c]):
        ok &= bool(np.allclose(a[c], b[c], rtol=1e-9, atol=0, equal_nan=True))
    else:
        ok &= a[c].equals(b[c])
sys.exit(0 if ok else 1)
PYEOF
}
t0=$(date +%s)
if [[ "${1:-}" == --full ]]; then
  echo "prepare.py (alignment QC, energies, MMseqs2 clusters)"
  mkdir -p "$W/shipped"
  mv "$W"/data/out/margin_proteomes.tsv "$W"/data/out/margin_shifts.npy "$W"/data/out/margin_shifts_index.tsv "$W/shipped/"
  $PY -I scripts/prepare.py "$W/data" ../simulations/inputs/aaindex3_MIYS960101.txt --threads "${THREADS:-4}" \
      > "$W/prepare.log"
  for f in margin_proteomes.tsv margin_shifts.npy margin_shifts_index.tsv; do
    check "prepare.py: $f equals the shipped one" cmp -s "$W/shipped/$f" "$W/data/out/$f"
  done
fi
echo "stats.py (contrasts, bootstrap, mixed model, robustness, lineage-wide losses)"
STATS=(margin_components.tsv margin_losses.tsv margin_robustness.tsv margin_shift_contrasts.tsv margin_stats.tsv
       margin_summary.json margin_units.tsv)
for f in "${STATS[@]}"; do rm -f "$W/data/out/$f"; done    # recomputed below; the shipped ones stay in data/out
$PY -I scripts/stats.py "$W/data" > "$W/stats.log" 2>&1
for f in "${STATS[@]}"; do
  case "$f" in
    *.json) check "stats.py: $f equals the shipped one" cmp -s "data/out/$f" "$W/data/out/$f" ;;
    *)      check "stats.py: $f equals the shipped one" same_table "data/out/$f" "$W/data/out/$f" ;;
  esac
done
grep -E "^ *(unit|genus) " "$W/stats.log" | head -4 | cut -c1-118 | sed "s/^/        /"
echo "demo: $ok passed, $bad failed, $(( $(date +%s) - t0 )) s"
exit $bad
