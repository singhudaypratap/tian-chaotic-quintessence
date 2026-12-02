"""Evidence checks requested in the pre-submission audit.

Subcommands
-----------
priors  FIT ENS
    Bayes factor (all fitted histories, and clean histories only) under three priors on the
    (lambda1, alpha) grid: (1) every grid point equally likely, as in the paper; (2) a continuous
    uniform prior over [6, 30] x [0.08, 0.8], integrated with trapezoid weights; (3) a log-uniform
    prior in both parameters, trapezoid weights in (ln lambda1, ln alpha).

sample  FIT ENS --n 120 --seed 1 --out-fit fit_sample.json --out-meta sample_meta.json
    Draws N histories with probability proportional to their weight in the background-stage
    Bayes factor (all peaks included), with replacement. Writes a FIT-format file holding only the
    drawn histories (class_field.py refits all of them with --top <number unique>) and a meta file
    with each draw and its background chi2 parts.

correct FIT ENS META CLASS_RESULTS
    Importance-sampling correction of the Bayes factor to the full CMB spectrum. For each drawn
    history i, delta_i = [chi2_CLASS(CMB+BAO+SN+tau) - same for LCDM]
                       - [chi2_bg(distance priors+BAO+SN) - same for LCDM].
    Growth and BBN terms are unchanged. Because draws follow the background posterior weight,
    B_full = B_bg * mean_i exp(-delta_i/2), an unbiased estimate; its error is bootstrapped.

Weights follow episode_weight.py exactly: w = scale * exp(-(chi2 - chi2_LCDM)/2) / n_histories / n_cells,
scale = n_candidates / n_fitted.
"""
import argparse
import json
import math
from collections import defaultdict

import numpy as np


def load(fit_path, ens_path):
    d = json.load(open(fit_path))
    L = d["lcdm"]
    cells = {(c["l1"], c["l2"], c["alpha"]): c for c in map(json.loads, open(ens_path))}
    fcs = [c for c in d["cells"] if c.get("fits")]
    ncell = len(d["cells"])
    rows = []
    for fc in fcs:
        k = (fc["l1"], fc["l2"], fc["alpha"])
        cell = cells.get(k)
        if cell is None:
            continue
        good = [r for r in fc["fits"] if isinstance(r, dict) and "error" not in r]
        scale = fc.get("n_candidates", len(good)) / max(len(good), 1)
        e = np.asarray(cell["S_edges"]); Nc = 0.5 * (e[1:] + e[:-1])
        for r in good:
            S = np.asarray(cell["candidates"][r["cand_index"]]["S"])
            z = np.exp(cell["N_end"] + r["dN"] - Nc) - 1
            sel = (z > 5e3) & (z < 3.7e8)
            peak = float((1 - S[sel] ** 2).max()) if sel.any() else 0.0
            w = scale * math.exp(-0.5 * (r["chi2"] - L["chi2"])) / fc["n_histories"] / ncell
            rows.append(dict(key=k, i=r["cand_index"], w=w, peak=peak, r=r))
    return d, rows, ncell


def trap_weights(vals, log=False):
    v = np.log(np.asarray(vals, float)) if log else np.asarray(vals, float)
    w = np.zeros(len(v))
    w[1:] += 0.5 * np.diff(v)
    w[:-1] += 0.5 * np.diff(v)
    return w / w.sum()


def cmd_priors(a):
    d, rows, ncell = load(a.fit, a.ensemble)
    l1s = sorted({c["l1"] for c in d["cells"]}); als = sorted({c["alpha"] for c in d["cells"]})
    R_all, R_clean = defaultdict(float), defaultdict(float)
    for x in rows:                                   # per-cell likelihood ratio (undo the 1/ncell)
        R_all[x["key"]] += x["w"] * ncell
        if x["peak"] < 0.01:
            R_clean[x["key"]] += x["w"] * ncell
    keys = [(c["l1"], c["l2"], c["alpha"]) for c in d["cells"]]
    for name, (wl, wa) in (("equal grid points", (None, None)),
                           ("continuous uniform (trapezoid)", (trap_weights(l1s), trap_weights(als))),
                           ("log-uniform (trapezoid in ln)", (trap_weights(l1s, True), trap_weights(als, True)))):
        out = []
        for R in (R_all, R_clean):
            if wl is None:
                B = sum(R[k] for k in keys) / len(keys)
            else:
                B = sum(R[k] * wl[l1s.index(k[0])] * wa[als.index(k[2])] for k in keys)
            out.append(B)
        print(f"{name:34s}: ln B all {math.log(out[0]):+.2f}, clean only {math.log(out[1]):+.2f}")


def cmd_sample(a):
    d, rows, ncell = load(a.fit, a.ensemble)
    w = np.array([x["w"] for x in rows]); p = w / w.sum()
    rng = np.random.default_rng(a.seed)
    draws = rng.choice(len(rows), size=a.n, replace=True, p=p)
    uniq, counts = np.unique(draws, return_counts=True)
    keep = defaultdict(list)
    for j in uniq:
        keep[rows[j]["key"]].append(rows[j]["r"])
    out = dict(d); out["cells"] = []
    for c in d["cells"]:
        k = (c["l1"], c["l2"], c["alpha"])
        if k in keep:
            out["cells"].append(dict(c, fits=keep[k]))
    json.dump(out, open(a.out_fit, "w"))
    L = d["lcdm"]
    Lbg = L["chi2_bao"] + L["chi2_sn"] + L.get("extra", {}).get("chi2_cmb", 0.0)
    meta = dict(n_draws=a.n, seed=a.seed, B_bg=float(w.sum()), lcdm_bg_dp_bao_sn=Lbg,
                draws=[dict(l1=rows[j]["key"][0], l2=rows[j]["key"][1], alpha=rows[j]["key"][2],
                            cand_index=rows[j]["i"], count=int(n), peak=rows[j]["peak"],
                            bg_dp_bao_sn=rows[j]["r"]["chi2_bao"] + rows[j]["r"]["chi2_sn"] + rows[j]["r"].get("chi2_cmb", 0.0),
                            bg_chi2=rows[j]["r"]["chi2"])
                       for j, n in zip(uniq, counts)])
    json.dump(meta, open(a.out_meta, "w"), indent=1)
    sh = defaultdict(float)
    for j, n in zip(uniq, counts):
        pk = rows[j]["peak"]
        sh["<0.01" if pk < 0.01 else "0.01-0.99" if pk < 0.99 else ">=0.99"] += n / a.n
    print(f"background ln B = {math.log(w.sum()):+.2f} from {len(rows)} fitted histories; "
          f"{a.n} draws, {len(uniq)} unique histories to refit with CLASS")
    print("draw shares by episode peak: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(sh.items())))


def cmd_correct(a):
    meta = json.load(open(a.meta))
    cr = json.load(open(a.class_results))
    ref = cr["lcdm"]["chi2"]
    got = {(r["tag"]["l1"], r["tag"]["l2"], r["tag"]["alpha"], r["tag"]["cand_index"]): r
           for r in cr["results"] if "error" not in r}
    ratios, missing, by = [], 0, defaultdict(list)
    for dr in meta["draws"]:
        r = got.get((dr["l1"], dr["l2"], dr["alpha"], dr["cand_index"]))
        if r is None:
            missing += dr["count"]; continue
        delta = (r["chi2"] - ref) - (dr["bg_dp_bao_sn"] - meta["lcdm_bg_dp_bao_sn"])
        x = math.exp(-0.5 * min(delta, 1400.0))
        ratios += [x] * dr["count"]
        pk = dr["peak"]
        by["<0.01" if pk < 0.01 else "0.01-0.99" if pk < 0.99 else ">=0.99"] += [delta] * dr["count"]
    ratios = np.array(ratios)
    m = ratios.mean()
    rng = np.random.default_rng(0)
    boot = np.array([rng.choice(ratios, len(ratios)).mean() for _ in range(2000)])
    lo, hi = np.percentile(boot, [16, 84])
    B = meta["B_bg"]
    print(f"draws used {len(ratios)} of {meta['n_draws']} (missing CLASS fits: {missing})")
    for k, v in sorted(by.items()):
        v = np.array(v)
        print(f"  peak {k:9s}: {len(v):3d} draws, delta (full - distance prior) median {np.median(v):+.1f}, "
              f"min {v.min():+.1f}, max {v.max():+.1f}")
    print(f"mean exp(-delta/2) = {m:.3e} (68% bootstrap {lo:.2e}-{hi:.2e})")
    print(f"background ln B = {math.log(B):+.2f}; full-spectrum ln B = {math.log(B * m):+.2f} "
          f"(68%: {math.log(B * max(lo, 1e-300)):+.2f} to {math.log(B * hi):+.2f})")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("priors"); p.add_argument("fit"); p.add_argument("ensemble")
    p = sp.add_parser("sample"); p.add_argument("fit"); p.add_argument("ensemble")
    p.add_argument("--n", type=int, default=120); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out-fit", default="fit_sample.json"); p.add_argument("--out-meta", default="sample_meta.json")
    p = sp.add_parser("correct"); p.add_argument("fit"); p.add_argument("ensemble")
    p.add_argument("meta"); p.add_argument("class_results")
    a = ap.parse_args()
    {"priors": cmd_priors, "sample": cmd_sample, "correct": cmd_correct}[a.cmd](a)


if __name__ == "__main__":
    main()
