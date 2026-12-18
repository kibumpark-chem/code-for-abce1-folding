#!/bin/bash
# Build the SMOG 2 C-alpha base models of one NBD1 (SMOG 2.4.5). Their output is shipped in inputs/smog2/, so this
# step is optional: it shows how those files were made.
#   bash scripts/build_smog2_base.sh sce   (from the simulations folder; also pab)
#     inputs/sce_nbd1.pdb -> inputs/smog2/sce_nbd1.adj.pdb
#                                inputs/smog2/sce_nbd1_CA.{gro,top,xml,contacts.CG,ndx}    10-12 model (-CA), unfolding
#                                inputs/smog2/sce_nbd1_CAg.{gro,top,xml,contacts,...}      Gaussian model (-CAgaussian),
#                                                                                          base of build_model.py
# Source: scripts/make_model.sh of the lab project (smog_adjustPDB + smog2 -CA) and the -CAgaussian call recorded in the
# headers of the shipped *_CAg files; paths changed. SMOG 2 must be on PATH, or SMOG_EXEC a command prefix that runs
# it, e.g. SMOG_EXEC="singularity exec smog2.sif". The comment lines of the shipped .top/.xml files carry the input
# file name only; the files are otherwise the SMOG 2 output.
set -euo pipefail

tag=${1:?usage: build_smog2_base.sh <sce|pab>}
SMOG_EXEC=${SMOG_EXEC:-}
cd inputs/smog2
$SMOG_EXEC bash -c "
  set -e
  smog_adjustPDB -removeH -i ../${tag}_nbd1.pdb -o ${tag}_nbd1.adj.pdb
  smog2 -i ${tag}_nbd1.adj.pdb -CA -OpenSMOG -dname ${tag}_nbd1_CA
  smog2 -i ${tag}_nbd1.adj.pdb -CAgaussian -OpenSMOG -dname ${tag}_nbd1_CAg
" > "smog2_${tag}.log" 2>&1
echo "wrote inputs/smog2/${tag}_nbd1_CA.* and ${tag}_nbd1_CAg.*  (log: inputs/smog2/smog2_${tag}.log)"
