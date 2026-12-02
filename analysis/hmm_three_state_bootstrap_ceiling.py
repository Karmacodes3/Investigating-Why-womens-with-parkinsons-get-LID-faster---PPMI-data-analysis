import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hmm_three_state as H; P = H.P
from scipy.stats import chi2
X = H.pack(H.v); mode = sys.argv[1]

if mode == "boot":
    b0, _ = H.fit(X, 3, True, starts=8, seed=31)
    pr = H.unpack(b0.x, 3, True); rng = np.random.default_rng(42); B = []
    def vec(p): return [*p["q12"], p["q21"], p["q23"], p["q32"], np.exp(p["beta"]), 1 - p["E1"][0, 0], 1 - p["E1"][1, 0], 1 - p["E1"][2, 0],
                        p["E1"][1, 2], p["E1"][2, 2], *p["E2"]]
    for i in range(100):
        w = np.bincount(rng.integers(0, X["n"], X["n"]), minlength=X["n"]).astype(float)
        r, _ = H.fit(X, 3, True, x0=b0.x, w=w); B.append(vec(H.unpack(r.x, 3, True)))
        if i % 20 == 19: print("boot", i + 1, flush=True)
    B = np.array(B)
    names = ["onset rate 0-2y", "onset rate 2-5y", "onset rate 5y+", "early -> none (remission)", "early -> established", "established -> early",
             "dose-cut rate ratio on improvement", "report positive | none (false report)", "report positive | early", "report positive | established",
             "report high | early", "report high | established", "examiner positive | none", "examiner positive | early", "examiner positive | established"]
    T = pd.DataFrame(dict(parameter=names, estimate=vec(pr), lo=np.percentile(B, 2.5, 0), hi=np.percentile(B, 97.5, 0)))
    print(T.round(3).to_string(index=False)); T.to_csv("hmm3_estimates.csv", index=False)
    b1, _ = H.fit(X, 3, False, starts=8, seed=30)
    lr = 2 * (b1.fun - b0.fun); print("dose-cut coefficient: LR = %.2f, p = %.3f" % (lr, chi2.sf(lr, 1)))

if mode == "ceiling":
    b1, _ = H.fit(X, 3, False, starts=8, seed=30); pr = H.unpack(b1.x, 3, False)
    PT = H.tables(pr, 12 * 30)[:, 0]                       # [band, months] -> 3x3
    SCHED = [X["T"][k, X["M"][k]] for k in range(X["n"])]
    band = lambda t: 0 if t <= 2 else (1 if t <= 5 else 2)
    pos_p = 1 - pr["E1"][:, 0]

    def sim(R2, mu, rng):
        n = X["n"]; score = rng.normal(size=n)
        T0 = np.exp(mu - np.sqrt(R2) * score + np.sqrt(1 - R2) * rng.normal(size=n))
        clean, noisy = [], []
        for k, t in enumerate(SCHED):
            st, prev, c, y = 0, T0[k], [], []
            started = False
            for tv in t:
                if tv < T0[k]:
                    st = 0
                else:
                    if not started: st, prev, started = 1, T0[k], True
                    mths = int(round((tv - prev) * 12)); pm = PT[band(tv), min(mths, PT.shape[1] - 1)][st]
                    st = int((rng.random() > pm.cumsum()).sum().clip(0, 2)); prev = tv
                c.append(tv >= T0[k]); y.append(rng.random() < pos_p[st])
            clean.append(np.array(c)); noisy.append(np.array(y))
        return score, clean, noisy

    def outcomes(seqs):
        T1, E1, T2, E2 = [], [], [], []
        for t, s in zip(SCHED, seqs):
            i = np.where(s)[0]; T1.append(t[i[0]] if len(i) else t[-1]); E1.append(len(i) > 0)
            j = np.where(s[:-1] & s[1:])[0]
            if len(j): T2.append(t[j[0]]); E2.append(True)
            elif s[-1] and len(s) >= 2: T2.append(t[-2]); E2.append(False)
            else: T2.append(t[-1]); E2.append(False)
        return np.array(T1), np.array(E1), np.array(T2), np.array(E2)

    rng = np.random.default_rng(0); lo, hi = 0.5, 4.0
    for _ in range(18):                                   # calibrate mu: share ever positive = observed 0.337
        mu = (lo + hi) / 2; e = np.mean([outcomes(sim(0.3, mu, rng)[2])[1].mean() for _ in range(4)])
        if e > 0.337: lo = mu
        else: hi = mu
    print("calibrated mu = %.2f" % mu); rows = []
    rng = np.random.default_rng(42)
    for R2 in (1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1):
        a = []
        for _ in range(30):
            sc, cl, no = sim(R2, mu, rng); tc, ec, _, _ = outcomes(cl); t1, e1, t2, e2 = outcomes(no)
            a.append([P._cidx(ec, tc, sc), P._cidx(e1, t1, sc), P._cidx(e2, t2, sc), e1.mean(), e2.mean()])
        m = np.mean(a, 0); rows.append(dict(R2=R2, C_error_free=m[0], C_first_report=m[1], C_sustained=m[2], ev_first=m[3], ev_sustained=m[4]))
        print("R2=%.2f  error-free C=%.3f | first-report outcome C=%.3f | sustained outcome C=%.3f | events %.2f / %.2f" % (R2, *m), flush=True)
    pd.DataFrame(rows).to_csv("hmm3_ceiling.csv", index=False)
