"""Second-audit checks.

evidence META CLASS_RESULTS FIT ENS [--lens LENS.json]
    Effective sample size of the importance weights, ln B against the number of draws
    (200 random orderings), and the contribution of each grid cell to the background and
    full-spectrum evidence.
device   [--n 20000]   Part IV and (10, 0.6): classification on CPU (NumPy) vs GPU, same starts.
lyap                   Largest Lyapunov exponent at Part IV and (10, 0.6) for several
                       integration times, steps and renormalisation intervals.
constraint [--n 20000] Largest |x^2 + y^2 + e^u - 1| produced by one RK4 step before the
                       renormalisation, over whole histories.
"""
import argparse
import json
import math
from collections import defaultdict

import numpy as np


def cmd_evidence(a):
    m = json.load(open(a.meta)); c = json.load(open(a.class_results))
    lens = {}
    if a.lens:
        lens = {tuple(r["cand"][i] for i in (0, 2, 3)): r["delta_chi2_lens"] for r in json.load(open(a.lens))["rows"]}
    ref = c["lcdm"]["chi2"]; L0 = m["lcdm_bg_dp_bao_sn"]
    got = {(r["tag"]["l1"], r["tag"]["alpha"], r["tag"]["cand_index"]): r for r in c["results"] if "error" not in r}
    r_list, cell = [], []
    for d in m["draws"]:
        k = (d["l1"], d["alpha"], d["cand_index"])
        delta = (got[k]["chi2"] - ref) - (d["bg_dp_bao_sn"] - L0) + lens.get(k, 0.0)
        r_list += [math.exp(-0.5 * min(delta, 1400))] * d["count"]
        cell += [(d["l1"], d["alpha"])] * d["count"]
    r = np.array(r_list); n = len(r); B = m["B_bg"]
    ess = r.sum() ** 2 / (r ** 2).sum()
    print(f"draws {n}; effective sample size of the importance weights {ess:.1f} ({100*ess/n:.0f}%)")
    rng = np.random.default_rng(0)
    for k in sorted({x for x in (20, 40, 60, 80, 100, n) if x <= n}):
        vals = [math.log(B * r[rng.permutation(n)[:k]].mean()) for _ in range(200)]
        print(f"  first {k:3d} draws: ln B = {np.mean(vals):+.2f} +- {np.std(vals):.2f} (spread over orderings)")
    # per-cell contributions
    d = json.load(open(a.fit)); Lr = d["lcdm"]["chi2"]; ncell = len(d["cells"])
    bg = defaultdict(float)
    for fc in d["cells"]:
        good = [x for x in fc.get("fits", []) if isinstance(x, dict) and "error" not in x]
        if not good:
            continue
        sc = fc.get("n_candidates", len(good)) / len(good)
        for x in good:
            bg[(fc["l1"], fc["alpha"])] += sc * math.exp(-0.5 * (x["chi2"] - Lr)) / fc["n_histories"] / ncell
    tb = sum(bg.values())
    fs = defaultdict(float)
    for w, k in zip(r, cell):
        fs[k] += w
    tf = sum(fs.values())
    # full-spectrum share of a cell = background share x (mean ratio in that cell / overall mean ratio);
    # estimated from the draws that fall in the cell, which follow the background weights
    print("cell (l1, alpha): background share, full-spectrum share (from the draws), draws")
    cnt = defaultdict(int)
    for k in cell:
        cnt[k] += 1
    for k in sorted(bg, key=lambda k: -bg[k])[:12]:
        print(f"  ({k[0]:g}, {k[1]:g}): {bg[k]/tb:.3f}  {fs.get(k, 0)/tf:.3f}  {cnt.get(k, 0)}")


def classify(o):
    g3 = (o["bbn_max"] < 0.04) & (o["cmb_max"] < 0.02) & (o["Ophi0"] > 0.6) & (o["Ophi0"] < 0.8) & (o["w0"] < -0.8)
    return g3, g3 & (o["gap_max"] < 0.01)


def starts(g, n, device):
    B = g.Backend(device)
    rng = np.random.default_rng(7)
    r = np.sqrt(rng.uniform(0.01, 0.9, n)); ang = rng.uniform(0.1, math.pi - 0.1, n)
    x, y = B.array(r * np.cos(ang)), B.array(r * np.sin(ang))
    th = B.array(rng.uniform(0, 2 * math.pi, n)); u = B.log(1.0 - x * x - y * y)
    return tuple(B.numpy(v).copy() for v in (x, y, th, u))


def cmd_device(a):
    import gpu_ensemble as g
    for l1, al in ((10.0, 0.24), (10.0, 0.6)):
        st = starts(g, a.n, "cpu" if g.HAVE_TORCH else "numpy")
        out = {}
        for dev in ("numpy", "cuda"):
            o, _, _, _ = g.run(l1, 0.01, al, a.n, 2e-3, 20.0, dev, 7, start_state=st)
            out[dev] = classify(o)
        p = [int(out[dv][0].sum()) for dv in out]; cl = [int(out[dv][1].sum()) for dv in out]
        diff3 = int((out["numpy"][0] != out["cuda"][0]).sum()); diffc = int((out["numpy"][1] != out["cuda"][1]).sum())
        print(f"({l1:g}, {al:g}), n={a.n}, 40 e-folds before BBN: pass CPU {p[0]} / GPU {p[1]}, clean {cl[0]} / {cl[1]}; "
              f"histories classified differently: {diff3} (pass), {diffc} (clean)", flush=True)


def cmd_lyap(a):
    import gpu_ensemble as g
    dev = "cuda" if g.HAVE_TORCH and g.torch.cuda.is_available() else "numpy"
    for l1, al in ((10.0, 0.24), (10.0, 0.6)):
        for T, dN, ren in ((100, 4e-3, 1.0), (300, 4e-3, 1.0), (1000, 4e-3, 1.0), (300, 2e-3, 1.0), (300, 4e-3, 0.5), (300, 4e-3, 2.0)):
            L = g.lyapunov(l1, 0.01, al, 1 / 3, dev, 1, m=2000, T=float(T), dN=dN, burn=150.0, renorm=ren)
            print(f"({l1:g}, {al:g}) radiation era: T={T:5d} dN={dN:g} renorm={ren:g}: "
                  f"lambda = {L['mean']:.4f} +- {L['stderr']:.4f}, positive fraction {L['frac_positive']:.2f}", flush=True)


def cmd_constraint(a):
    import gpu_ensemble as g
    worst = [0.0]
    orig = g.Backend.renormalise

    def rec(self, x, y, th, u):
        s = x * x + y * y + self.exp(u)
        worst[0] = max(worst[0], float(self.numpy(abs(s - 1.0)).max()))
        return orig(self, x, y, th, u)
    g.Backend.renormalise = rec
    dev = "cuda" if g.HAVE_TORCH and g.torch.cuda.is_available() else "numpy"
    for l1, al in ((10.0, 0.24), (10.0, 0.6), (30.0, 0.15)):
        worst[0] = 0.0
        st = starts(g, a.n, dev)
        g.run(l1, 0.01, al, a.n, 2e-3, 20.0, dev, 7, start_state=st)
        print(f"({l1:g}, {al:g}): largest |x^2+y^2+e^u-1| after one RK4 step, before renormalisation: {worst[0]:.2e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("evidence"); p.add_argument("meta"); p.add_argument("class_results"); p.add_argument("fit"); p.add_argument("ensemble")
    p.add_argument("--lens", default=None)
    p = sp.add_parser("device"); p.add_argument("--n", type=int, default=20000)
    sp.add_parser("lyap")
    p = sp.add_parser("constraint"); p.add_argument("--n", type=int, default=20000)
    a = ap.parse_args()
    {"evidence": cmd_evidence, "device": cmd_device, "lyap": cmd_lyap, "constraint": cmd_constraint}[a.cmd](a)


if __name__ == "__main__":
    main()
