"""
SYNTHETIC RECOVERY OF A PLANTED INCREMENTAL SIGNAL  (pre-specified 16 Nov 2026)

Real covariates (DaTscan comparison subset, any-dyskinesia rows). Outcomes are
simulated so that:
  * the clinical benchmark carries its real fitted effect, scaled so the
    benchmark-only C-index matches the observed one;
  * the DaTscan block carries a PLANTED extra signal gamma * g(Z), g scaled to
    unit variance, gamma in {0, 0.25, 0.5, 0.75};
  * n, censoring rate and covariate matrix equal the real comparison.
Two signal shapes, fixed across strengths and replicates:
  linear     g = z(min putamen SBR)
  nonlinear  g = z( 1[min putamen < -0.5 SD] + z(caudate)*z(age) + 0.5*(z(putamen)^2 - 1) )
5 replicates per cell. Each dataset goes through the SAME benchmark-vs-
benchmark+modality nested-CV test, under the same four model classes and grids
as the real analysis (multi_model.py).
"""
import sys, time, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P, multi_model as M
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

GAMMAS, SHAPES, REPS = [0.25, 0.5, 0.75], ["linear", "nonlinear"], 5
M.N_BOOT = 500
z = lambda x: (x - x.mean()) / x.std()

data, blocks, bench = P.load_ppmi(verbose=False)
mc = blocks["DaTscan"]
d = data.copy(); d["time"], d["ev"] = d.time_dysk, d.ev_dysk
d = d.dropna(subset=["time", "ev"] + bench); d = d[d.time > 0]; d = d[d[mc].notna().all(axis=1)]
n, cens_target, med_fu = len(d), 1 - d.ev.mean(), d.time.median()
Xb, Xm = d[bench].values.astype(float), d[bench + mc].values.astype(float)
Zb = (Xb - Xb.mean(0)) / Xb.std(0)
real = CoxPHSurvivalAnalysis(alpha=1.0).fit(Zb, Surv.from_arrays(d.ev.astype(bool).values, d.time.values))
lp = z(Zb @ real.coef_)
put, cau, pmin, age = z(d.PUTAMEN_REF_CWM.values), z(d.CAUDATE_REF_CWM.values), z(d.put_min.values), z(d.age.values)
G = {"linear": z(pmin), "nonlinear": z((pmin < -0.5).astype(float) + cau * age + 0.5 * (put ** 2 - 1))}


def simulate(eta, seed):
    r = np.random.default_rng(seed)
    T = (-np.log(r.uniform(size=n)) / np.exp(eta)) ** (1 / 1.3)
    T = T / np.median(T) * med_fu * 2
    u = r.exponential(1.0, size=n)
    lo, hi = 1e-3, 1e4
    for _ in range(60):                     # bisect censoring scale to the real censoring rate
        mid = np.sqrt(lo * hi)
        if (T > u * mid).mean() > cens_target: lo = mid
        else: hi = mid
    C = u * mid
    return (T <= C), np.minimum(T, C)


def oracle_c(eta, seed):
    e, t = simulate(eta, seed)
    return M.cidx(e, t, eta)

# calibrate benchmark strength so the benchmark-only oracle C equals the observed ridge benchmark (0.666)
lo, hi = 0.0, 3.0
for _ in range(25):
    b = (lo + hi) / 2
    c = np.mean([M.cidx(*simulate(b * lp, 900 + s), b * lp) for s in range(20)])
    if c < 0.666: lo = b
    else: hi = b
B = b

if __name__ == "__main__":
    part, nparts, outfile = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    cells = [("none", 0.0, r) for r in range(REPS)] + [(s, g, r) for s in SHAPES for g in GAMMAS for r in range(REPS)]
    print("n=%d censoring=%.3f benchmark scale b=%.3f cells=%d" % (n, cens_target, B, len(cells)), flush=True)
    rows = []
    for ci, (shape, gam, rep) in enumerate(cells):
        if ci % nparts != part:
            continue
        g = G["linear"] if shape == "none" else G[shape]
        eta = B * lp + gam * g
        e, t = simulate(eta, 10000 + ci)
        oracle = M.cidx(e, t, eta) - M.cidx(e, t, B * lp)       # gain available in principle
        rng = np.random.default_rng(ci)
        for model in ["ridge", "rsf", "gbs", "mlp"]:
            t0 = time.time()
            Rb, Rm = [M.oof(model, Xb, e, t, 0)], [M.oof(model, Xm, e, t, 0)]
            cb, cm = M.cidx(e, t, Rb[0]), M.cidx(e, t, Rm[0])
            l, h, p = M.boot_delta(e, t, Rm, Rb, rng)
            rows.append(dict(shape=shape, gamma=gam, rep=rep, model=model, events=int(e.sum()), oracle_gain=oracle,
                             bench=cb, mod=cm, delta=cm - cb, lo=l, hi=h, p=p))
            pd.DataFrame(rows).to_csv(outfile, index=False)
            print("%-9s g=%.2f rep%d %-5s ev=%3d oracle=%+.3f bench=%.3f delta=%+.4f (%+.4f,%+.4f) [%ds]" %
                  (shape, gam, rep, model, e.sum(), oracle, cb, cm - cb, l, h, time.time() - t0), flush=True)
