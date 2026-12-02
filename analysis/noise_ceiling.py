"""
NOISE CEILING  (pre-specified 16 Nov 2026)

How much can the instrument alone lower the C-index?

Real Part IV visit schedules are kept. Each patient gets a known risk score and
a TRUE onset time: log T = mu - sqrt(R2)*score + sqrt(1-R2)*noise (SD of log T
fixed at 1). R2 = 1 means onset is perfectly determined by the score.
The instrument then mis-reports:
   before true onset  a visit is positive with probability f  (false report)
   after true onset   a visit is positive with probability p  (missed -> "reversion")
f, p and mu are calibrated to three observed quantities: share of patients ever
positive, share of first positives that revert at the next visit, and share of
all positive visits followed by a negative one.
ASSUMPTION, deliberately pessimistic: every observed reversion is measurement
error. If some are real remissions, the instrument is better than modelled, so
the ceiling reported here is a LOWER bound.
Reported: C-index of the known score against (a) the error-free outcome,
(b) the observed-style outcome (first positive), (c) the sustained outcome.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P

data, blocks, bench = P.load_ppmi(verbose=False)
p4 = P._read("MDS-UPDRS_Part_IV")
for c in ["NP4WDYSK", "NP4DYSKI"]:
    p4[c] = pd.to_numeric(p4[c], errors="coerce"); p4.loc[p4[c] > 4, c] = np.nan
p4["dt"] = P._dt(p4.INFODT)
ls = data.ls.dropna()
v = p4[p4.PATNO.isin(ls.index) & p4.dt.notna() & p4[["NP4WDYSK", "NP4DYSKI"]].notna().any(axis=1)].copy()
v["t"] = (v.dt - v.PATNO.map(ls)).dt.days / 365.25
v = v[v.t > 0]
v["pos"] = (v.NP4WDYSK.fillna(0) > 0) | (v.NP4DYSKI.fillna(0) > 0)
v = v.groupby(["PATNO", "t"], as_index=False).pos.max().sort_values(["PATNO", "t"])
SCHED = [g.t.values for _, g in v.groupby("PATNO")]
REAL = [g.pos.values for _, g in v.groupby("PATNO")]


def stats(seqs):
    ever = first_rev = first_n = rev = npos = 0
    for s in seqs:
        i = np.where(s)[0]
        if len(i):
            ever += 1
            if i[0] < len(s) - 1:
                first_n += 1; first_rev += (not s[i[0] + 1])
        a, b = s[:-1], s[1:]
        npos += a.sum(); rev += (a & ~b).sum()
    return np.array([ever / len(seqs), first_rev / max(first_n, 1), rev / max(npos, 1)])


def outcomes(seqs):
    """first-positive and sustained outcomes, same rules as the real analysis"""
    T1, E1, T2, E2 = [], [], [], []
    for t, s in zip(SCHED, seqs):
        i = np.where(s)[0]
        T1.append(t[i[0]] if len(i) else t[-1]); E1.append(len(i) > 0)
        j = np.where(s[:-1] & s[1:])[0]
        if len(j): T2.append(t[j[0]]); E2.append(True)
        elif s[-1] and len(s) >= 2: T2.append(t[-2]); E2.append(False)
        else: T2.append(t[-1]); E2.append(False)
    return np.array(T1), np.array(E1), np.array(T2), np.array(E2)


def simulate(R2, mu, f, p, rng):
    n = len(SCHED)
    score = rng.normal(size=n)
    T = np.exp(mu - np.sqrt(R2) * score + np.sqrt(1 - R2) * rng.normal(size=n))
    clean = [t >= T[k] for k, t in enumerate(SCHED)]
    noisy = [np.where(c, rng.random(len(c)) < p, rng.random(len(c)) < f) for c in clean]
    return score, clean, noisy


TARGET = stats(REAL)


def loss(par, R2=0.3, reps=6):
    mu, f, p = par
    rng = np.random.default_rng(0)
    s = np.mean([stats(simulate(R2, mu, f, p, rng)[2]) for _ in range(reps)], axis=0)
    return ((s - TARGET) ** 2).sum()


if __name__ == "__main__":
    from scipy.optimize import minimize
    print("observed: ever positive %.3f | first positive reverts %.3f | any positive visit followed by negative %.3f" % tuple(TARGET))
    best = None
    for mu0 in (1.5, 2.0, 2.5):
        for f0 in (0.01, 0.03, 0.06):
            for p0 in (0.6, 0.75, 0.9):
                l = loss((mu0, f0, p0))
                if best is None or l < best[0]: best = (l, (mu0, f0, p0))
    r = minimize(loss, best[1], method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-7, maxiter=300))
    mu, f, p = r.x
    rng = np.random.default_rng(1)
    fit = np.mean([stats(simulate(0.3, mu, f, p, rng)[2]) for _ in range(20)], axis=0)
    print("calibrated: false-report rate f=%.3f per visit, detection p=%.3f per visit, mu=%.2f" % (f, p, mu))
    print("simulated : ever positive %.3f | first positive reverts %.3f | any positive followed by negative %.3f" % tuple(fit))
    rows = []
    rng = np.random.default_rng(42)
    for R2 in (1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.05):
        a = []
        for _ in range(30):
            score, clean, noisy = simulate(R2, mu, f, p, rng)
            tc, ec, _, _ = outcomes(clean); t1, e1, t2, e2 = outcomes(noisy)
            a.append([P._cidx(ec, tc, score), P._cidx(e1, t1, score), P._cidx(e2, t2, score), e1.mean(), e2.mean()])
        m, sd = np.mean(a, 0), np.std(a, 0)
        rows.append(dict(R2=R2, C_error_free=m[0], C_observed=m[1], sd_observed=sd[1], C_sustained=m[2], ev_obs=m[3], ev_sus=m[4]))
        print("R2=%.2f  error-free C=%.3f | observed-style C=%.3f (sd %.3f) | sustained C=%.3f | events %.2f / %.2f" %
              (R2, m[0], m[1], sd[1], m[2], m[3], m[4]), flush=True)
    pd.DataFrame(rows).to_csv("noise_ceiling_results.csv", index=False)
