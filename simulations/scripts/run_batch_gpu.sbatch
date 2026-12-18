#!/bin/bash
#SBATCH -J smog_fold
#SBATCH -p gpu_test
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 12:00:00
#SBATCH -o %x_%j.out
# Source: 08_nonnative/scripts/run_gpu_batch.sbatch of the lab project, copied unchanged except for the paths (ROOT,
# PY, RUNNER and MODEL below), the job name and the log path. Partition, GPU and time limits are those of the FAS RC
# Cannon cluster; change them for another cluster.
# Many run_folding.py trajectories in one job, <= MAXPER (16) running per GPU, each GPU under its own CUDA MPS
# daemon. The 230-bead model is latency bound: on an A100 MIG 3g.20gb slice one process
# runs 28k steps/s; without MPS concurrent processes only time-share (8 x 3.2k), with MPS
# 8 run at 14.8k each (119k aggregate). CUDA sees one MIG instance per process,
# so every process and its daemon get CUDA_VISIBLE_DEVICES = one device UUID.
# Request --gres=gpu:N and -c 8N (one core per trajectory; gpu_test refuses > 8 cores per GPU).
#
# JOBLIST: one or more space-separated files, one trajectory per line:
#     <out prefix> <temperature> <seed> <start: native | path> <steps> [extra runner args...]
# The paper's job lists name the model on each line (--model <prefix>); MODEL, if set, is passed before the extra args.
# Paths in the job lists are relative to the simulations folder (ROOT).
# Trajectory k runs on device k mod N. Re-submitting the same JOBLIST resumes every
# trajectory from its checkpoint; finished ones (<out>_done.txt present) are skipped.
# Submit from the simulations folder, with the environment's python on PATH or in PY:
#     sbatch --export=ALL,JOBLIST=joblists/sce_H100.txt scripts/run_batch_gpu.sbatch
#     sbatch --export=ALL,JOBLIST=joblists/unfolding_sce.txt,RUNNER=scripts/run_unfolding.py scripts/run_batch_gpu.sbatch
set -uo pipefail
P=${SMOG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
PY=${PY:-python}
RUNNER=${RUNNER:-scripts/run_folding.py}
MODEL=${MODEL:-}
modelarg=(); [[ -n "$MODEL" ]] && modelarg=(--model "$MODEL")
cd "$P"
nvidia-smi -L
mapfile -t DEV < <(nvidia-smi -L | grep -oE "MIG-[0-9a-f-]+")
(( ${#DEV[@]} )) || mapfile -t DEV < <(nvidia-smi -L | grep -oE "GPU-[0-9a-f-]+")
echo "devices (${#DEV[@]}): ${DEV[*]}"

mps_env() {  # environment of device $1's MPS daemon and clients
  echo CUDA_VISIBLE_DEVICES=${DEV[$1]} CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_${SLURM_JOB_ID}_$1 \
       CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_${SLURM_JOB_ID}_$1
}
for g in "${!DEV[@]}"; do
  env $(mps_env $g) bash -c 'mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY && nvidia-cuda-mps-control -d' \
    && echo "MPS daemon $g started"
done
trap 'for g in "${!DEV[@]}"; do echo quit | env $(mps_env $g) nvidia-cuda-mps-control; done' EXIT

# At most MAXPER trajectories per device at a time: with ~30 per MIG slice under MPS, CUDA context creation failed
# ("No compatible CUDA device is available") for a third of them (2026-10-30); the rest queue and start as slots free.
MAXPER=${MAXPER:-16}
declare -A DEVOF
free_dev() {  # print a device with < MAXPER live trajectories, or nothing
  local g n p
  for g in "${!DEV[@]}"; do
    n=0
    for p in "${!DEVOF[@]}"; do
      if kill -0 "$p" 2>/dev/null; then [[ ${DEVOF[$p]} == "$g" ]] && n=$(( n + 1 )); else unset "DEVOF[$p]"; fi
    done
    (( n < MAXPER )) && { echo "$g"; return; }
  done
}
k=0
while read -r out T seed start steps extra; do
  [[ -z "$out" || "$out" == \#* ]] && continue
  if [[ -e "${out}_done.txt" ]]; then echo "skip $out (done)"; continue; fi
  mkdir -p "$(dirname "$out")"
  startarg=(); [[ "$start" != native ]] && startarg=(--start "$start")
  until g=$(free_dev) && [[ -n "$g" ]]; do wait -n; done
  k=$(( k + 1 ))
  env $(mps_env $g) $PY "$RUNNER" "${modelarg[@]}" --temperature "$T" --seed "$seed" --steps "$steps" \
      "${startarg[@]}" --platform CUDA --resume --out "$out" $extra > "${out}.stdout" 2>&1 &
  DEVOF[$!]=$g
done < <(cat $JOBLIST)
echo "launched $k trajectories on ${#DEV[@]} device(s), <= $MAXPER per device at a time: $(date)"
wait
echo "all done: $(date)"
