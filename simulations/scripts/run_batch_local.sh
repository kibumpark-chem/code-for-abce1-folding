#!/bin/bash
# Run a job list (the format of run_batch_gpu.sbatch) on any machine, NPROC trajectories at a time (default 1).
#     <out prefix> <temperature> <seed> <start: native | path> <steps> [extra runner args...]
# Run from the simulations folder:
#     NPROC=4 PLATFORM=CPU scripts/run_batch_local.sh joblists/sce_H100.txt
#     RUNNER=scripts/run_unfolding.py scripts/run_batch_local.sh joblists/unfolding_sce.txt
# PLATFORM is the OpenMM platform (CPU, CUDA, OpenCL; default CPU). Finished runs (<out>_done.txt) are skipped and
# unfinished ones resume from their checkpoint, as in run_batch_gpu.sbatch.
set -euo pipefail
PY=${PY:-python}
RUNNER=${RUNNER:-scripts/run_folding.py}
NPROC=${NPROC:-1}
PLATFORM=${PLATFORM:-CPU}
export PY RUNNER PLATFORM
one() {
  read -r out T seed start steps extra <<< "$1"
  [[ -e "${out}_done.txt" ]] && { echo "skip $out (done)"; return 0; }
  mkdir -p "$(dirname "$out")"
  startarg=(); [[ "$start" != native ]] && startarg=(--start "$start")
  echo "run $out"
  $PY "$RUNNER" --temperature "$T" --seed "$seed" --steps "$steps" ${startarg[@]+"${startarg[@]}"} --platform "$PLATFORM" \
      --resume --out "$out" $extra > "${out}.stdout" 2>&1 || echo "FAILED $out (see ${out}.stdout)"
}
export -f one
cat "$@" | grep -v '^#' | grep -v '^[[:space:]]*$' | tr '\n' '\0' | xargs -0 -P "$NPROC" -I{} bash -c 'one "$1"' _ {}
