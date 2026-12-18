#!/bin/bash
# Runs both demos; each prints PASS or FAIL for every check (about 1.5 min on a desktop CPU). With the environment of
# environment.yml active:
#     bash run_demo.sh           simulations, then bioinformatics
#     bash run_demo.sh --full    the bioinformatics demo also reruns prepare.py (MMseqs2): about 1.5 min more
# Expected output: simulations/demo/expected/demo_output.txt, bioinformatics/demo/expected/demo_output.txt
# (demo_output_full.txt with --full).
set -uo pipefail
cd "$(dirname "$0")"
echo "== simulations (simulations/demo/run_demo.sh)"
bash simulations/demo/run_demo.sh; a=$?
echo
echo "== bioinformatics (bioinformatics/demo/run_demo.sh $*)"
bash bioinformatics/demo/run_demo.sh "$@"; b=$?
echo
if (( a == 0 && b == 0 )); then echo "both demos passed"; else echo "a demo failed: see the FAIL lines above"; fi
exit $(( a != 0 || b != 0 ))
