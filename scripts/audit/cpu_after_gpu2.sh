#!/bin/sh
# CPU queue 2, restarted with one thread per process (the first version oversubscribed the CPU:
# NumPy/BLAS and CLASS/OpenMP each start their own threads in every worker).
# Skips any background fit whose output already holds every cell.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$HOME/cfc_followup" || exit 1
PY="$HOME/miniconda3/bin/python3"
P=16
mkdir -p logs audit
ncells() { $PY -c "import json,sys
try: print(len(json.load(open(sys.argv[1]))['cells']))
except Exception: print(0)" "$1"; }
nens() { wc -l < "$1"; }
fitset() {  # $1 = ensemble name without .jsonl, under audit/
  E=audit/$1.jsonl; F=audit/fit_$1_all.json
  if [ "$(ncells $F)" -lt "$(nens $E)" ]; then
    $PY fit_survivors.py $E --cmb --growth --bbn --procs $P --out $F > logs/fit_$1.log 2>&1
  fi
  $PY posterior_grid.py $F > audit/posterior_$1.txt 2>&1
  $PY episode_weight.py $F $E > audit/episode_$1.txt 2>&1
  $PY evidence_tools.py priors $F $E > audit/priors_$1.txt 2>&1
}
fitset grid_phys10_l2_0.01
$PY evidence_tools.py sample audit/fit_grid_phys10_l2_0.01_all.json audit/grid_phys10_l2_0.01.jsonl --n 120 --seed 2 \
    --out-fit audit/fit_sample_phys10.json --out-meta audit/sample_meta_phys10.json > audit/sample_phys10.txt 2>&1
fitset fine_phys10
fitset fine_phys20
for S in fine_phys10 fine_phys20; do
  $PY class_field.py audit/fit_${S}_all.json audit/$S.jsonl --top 30 --procs $P --maxfev 250 --rounds 3 \
      --out audit/class_$S.json > logs/class_$S.log 2>&1
done
NU=$($PY -c "import json;print(len(json.load(open('audit/sample_meta_phys10.json'))['draws']))")
$PY class_field.py audit/fit_sample_phys10.json audit/grid_phys10_l2_0.01.jsonl --top $NU --procs $P --maxfev 250 --rounds 3 \
    --out audit/class_sample_phys10.json > logs/class_sample_phys10.log 2>&1
$PY evidence_tools.py correct audit/fit_grid_phys10_l2_0.01_all.json audit/grid_phys10_l2_0.01.jsonl \
    audit/sample_meta_phys10.json audit/class_sample_phys10.json > audit/evidence_full_phys10.txt 2>&1
echo "cpu_after_gpu2 done $(date)" >> logs/cpu_audit.log
