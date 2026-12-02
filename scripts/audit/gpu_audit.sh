#!/bin/sh
# GPU queue for the audit experiments. Each stage writes a flag file when done.
cd "$HOME/cfc_followup" || exit 1
PY="$HOME/miniconda3/bin/python3"
mkdir -p logs audit
echo "start $(date)" > logs/gpu_audit.log
# 1. step check on identical starts
$PY step_check.py --n 200000 --burn 20 --cells 10:0.24,10:0.6 --out audit/step_check.json > logs/step_check.log 2>&1
echo "step check done $(date)" >> logs/gpu_audit.log
# 2. physical pre-histories giving ~30 and ~35 e-folds before BBN (tracked history already holds ~20)
$PY burn_scan.py --n 200000 --burns 10,15 --out audit/phys_burn_1015.jsonl > logs/phys_burn_1015.log 2>&1
$PY burn_scan.py --cells 10:0.24 --n 2000000 --burns 10,15 --out audit/phys_part4_1015.jsonl > logs/phys_part4_1015.log 2>&1
echo "burn scans done $(date)" >> logs/gpu_audit.log
# 3. full ensembles with a 10 e-fold pre-history (~30 e-folds before BBN), for fits and evidence
$PY gpu_ensemble.py --grid --burn 10 --n 500000 --no-lyap --out audit/grid_phys10_l2_0.01.jsonl > logs/grid_phys10.log 2>&1
touch audit/FLAG_grid_phys10
echo "grid phys10 done $(date)" >> logs/gpu_audit.log
# 4. finer grid around the window, pre-histories 10 and 20
for B in 10 20; do
  for L1 in 8 9 10 11 12 13 14; do
    for AL in 0.6 0.65 0.7 0.75 0.8; do
      $PY gpu_ensemble.py --l1 $L1 --alpha $AL --burn $B --n 500000 --no-lyap --out audit/fine_phys$B.jsonl >> logs/fine_phys$B.log 2>&1
    done
  done
  touch audit/FLAG_fine_phys$B
  echo "fine grid burn $B done $(date)" >> logs/gpu_audit.log
done
echo "all GPU stages done $(date)" >> logs/gpu_audit.log
