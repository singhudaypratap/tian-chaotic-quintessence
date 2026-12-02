"""Step-size check at the level of individual histories (audit item).

The same starting states (drawn as in burn_scan.py, seed 7, uniform prior) are evolved with
dN = 2e-3, 1e-3 and 5e-4, including the radiation-era pre-history. For each step we record which
histories pass all three tests and which are clean, and report the pass rates and how many
histories change class relative to the finest step.

Usage: python3 step_check.py [--n 200000] [--burn 20] [--cells 10:0.24,10:0.6]
"""
import argparse
import json
import math

import numpy as np

import gpu_ensemble as g


def classify(o):
    g3 = (o["bbn_max"] < 0.04) & (o["cmb_max"] < 0.02) & (o["Ophi0"] > 0.6) & (o["Ophi0"] < 0.8) & (o["w0"] < -0.8)
    return g3, g3 & (o["gap_max"] < 0.01)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--burn", type=float, default=20.0)
    ap.add_argument("--cells", default="10:0.24,10:0.6")
    ap.add_argument("--steps", default="2e-3,1e-3,5e-4")
    ap.add_argument("--out", default="step_check.json")
    ap.add_argument("--device", default="cuda" if g.HAVE_TORCH and g.torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    steps = [float(s) for s in a.steps.split(",")]
    res = []
    for c in a.cells.split(","):
        l1, al = (float(v) for v in c.split(":"))
        B = g.Backend(a.device)
        rng = np.random.default_rng(7)
        r = np.sqrt(rng.uniform(0.01, 0.9, a.n)); ang = rng.uniform(0.1, math.pi - 0.1, a.n)
        x, y = B.array(r * np.cos(ang)), B.array(r * np.sin(ang))
        th = B.array(rng.uniform(0, 2 * math.pi, a.n)); u = B.log(1.0 - x * x - y * y)
        st = tuple(B.numpy(v).copy() for v in (x, y, th, u))
        cls = {}
        for dN in steps:
            o, _, _, _ = g.run(l1, 0.01, al, a.n, dN, a.burn, a.device, 7, start_state=st)
            cls[dN] = classify(o)
        fine = cls[steps[-1]]
        row = dict(l1=l1, alpha=al, n=a.n, burn=a.burn, steps={})
        for dN in steps:
            p3, pc = cls[dN]
            row["steps"][str(dN)] = dict(pass3=int(p3.sum()), clean=int(pc.sum()),
                                         pass3_changed_vs_finest=int((p3 != fine[0]).sum()),
                                         clean_changed_vs_finest=int((pc != fine[1]).sum()))
        res.append(row)
        print(f"l1={l1:g} alpha={al:g}, n={a.n}, pre-history {a.burn:g}: " + "; ".join(
            f"dN={dN:g}: pass {v['pass3']}, clean {v['clean']}, changed vs finest {v['pass3_changed_vs_finest']}/{v['clean_changed_vs_finest']}"
            for dN, v in zip(steps, row["steps"].values())), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
