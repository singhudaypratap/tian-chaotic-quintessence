# Robustness checks added in v1.1.0

Numbers quoted in the paper (Tian_quintessence_NPB, v4 and later). Scripts are in
`scripts/audit/`, outputs in `results/audit/`.

| Check | Script | Output | Result |
|---|---|---|---|
| Step size (2e-3, 1e-3, 5e-4) | step_check.py | step_check.json | identical classification of 2e5 histories at Part IV and (10, 0.6) |
| CPU (NumPy) vs GPU (PyTorch) | audit_extra.py device | audit2.txt | 2 x 2e4 histories, 0 classified differently |
| Constraint x^2+y^2+e^u=1 before renormalisation | audit_extra.py constraint | audit2.txt | 8e-11 at l1=10; 1.8e-8 at (30, 0.15) |
| Finite-time Lyapunov exponent vs T, dN, renorm | audit_extra.py lyap | audit2.txt | Table 7 of the paper |
| Clean Part IV histories rebuilt | part4_clean.py | phys_part4_1015.jsonl | 170 pass / 15 clean at 20 e-folds |
| CMB lensing at stored best fits (ACT DR6 v1.2) | lensing_check.py | lensing_sample_phys20.json | Section 4.3 |
| Full-spectrum evidence by importance sampling | evidence_tools.py, audit_extra.py evidence | evidence_full_phys20.txt, evidence_full_phys10.txt, audit2.txt | ln B = -10.1 (40 e-folds), -10.0 with lensing, -10.2 (30); ESS 45, 51, 21 of 120 |
| Fine grid l1 = 8-14, alpha = 0.6-0.8 | gpu_audit.sh, cpu_after_gpu2.sh | fine_phys10.jsonl, fine_phys20.jsonl, class_fine_*.json | background ln B -9.3 (40), -9.8 (30) |

File names: `phys20` = 40 e-folds of radiation-era evolution before nucleosynthesis,
`phys10` = 30, `phys40` = 60 (the tracked history starts about 20 e-folds before BBN).

Large ensemble files (`*.jsonl`, `fit_grid_*_all.json`) are not in this repository;
they are in `ensembles_v1.1.0.tar.gz` on Zenodo (concept DOI 10.5281/zenodo.24456011).
