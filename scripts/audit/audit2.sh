#!/bin/sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$HOME/cfc_followup"; PY="$HOME/miniconda3/bin/python3"; O=audit/audit2.txt
echo "== evidence 40 e-folds, primary" > $O
$PY audit_extra.py evidence audit/sample_meta_phys20.json audit/class_sample_phys20.json fit_grid_phys20_all.json grid_phys20_l2_0.01.jsonl >> $O 2>&1
echo "== evidence 40 e-folds, with lensing" >> $O
$PY audit_extra.py evidence audit/sample_meta_phys20.json audit/class_sample_phys20.json fit_grid_phys20_all.json grid_phys20_l2_0.01.jsonl --lens audit/lensing_sample_phys20.json >> $O 2>&1
echo "== evidence 30 e-folds, primary" >> $O
$PY audit_extra.py evidence audit/sample_meta_phys10.json audit/class_sample_phys10.json audit/fit_grid_phys10_l2_0.01_all.json audit/grid_phys10_l2_0.01.jsonl >> $O 2>&1
echo "== constraint" >> $O; $PY audit_extra.py constraint >> $O 2>&1
echo "== lyapunov" >> $O; $PY audit_extra.py lyap >> $O 2>&1
echo "== cpu vs gpu" >> $O; $PY audit_extra.py device >> $O 2>&1
echo "done $(date)" >> $O
