#!/bin/sh
# CPU queue 1: full-spectrum evidence from a weighted random sample of the existing 20 e-fold fits.
cd "$HOME/cfc_followup" || exit 1
PY="$HOME/miniconda3/bin/python3"
P=10
mkdir -p logs audit
$PY evidence_tools.py priors fit_grid_phys20_all.json grid_phys20_l2_0.01.jsonl > audit/priors_phys20.txt 2>&1
$PY evidence_tools.py priors fit_grid_phys40_all.json grid_phys40_l2_0.01.jsonl > audit/priors_phys40.txt 2>&1
$PY evidence_tools.py sample fit_grid_phys20_all.json grid_phys20_l2_0.01.jsonl --n 120 --seed 1 \
    --out-fit audit/fit_sample_phys20.json --out-meta audit/sample_meta_phys20.json > audit/sample_phys20.txt 2>&1
NU=$($PY -c "import json;print(len(json.load(open('audit/sample_meta_phys20.json'))['draws']))")
$PY class_field.py audit/fit_sample_phys20.json grid_phys20_l2_0.01.jsonl --top $NU --procs $P --maxfev 250 --rounds 3 \
    --out audit/class_sample_phys20.json > logs/class_sample_phys20.log 2>&1
$PY evidence_tools.py correct fit_grid_phys20_all.json grid_phys20_l2_0.01.jsonl audit/sample_meta_phys20.json \
    audit/class_sample_phys20.json > audit/evidence_full_phys20.txt 2>&1
echo "cpu_sample done $(date)" >> logs/cpu_audit.log
