"""
MULTI-MODEL ARM -- incremental value within each model class.

Benchmark vs benchmark+modality under each model class, on identical rows,
identical outer folds, hyper-parameters tuned by nested CV separately per arm.

MODELS AND GRIDS WERE FIXED BEFORE ANY RESULT WAS SEEN (16 Nov 2026):
    ridge   ridge Cox                 alpha in {0.01, 0.1, 1, 10, 100}             [primary]
    rsf     random survival forest    300 trees, max_features=sqrt,
                                      min_samples_leaf in {5, 15, 40}
    gbs     gradient-boosted Cox      lr 0.05, subsample 0.8, depth in {1, 2},
                                      trees in {50, 100, 200}
    mlp     1-hidden-layer MLP, Cox   tanh, Adam lr 0.01, 300 epochs,
            partial-likelihood loss   (hidden, weight decay) in
                                      {(4,.01), (4,.1), (16,.01), (16,.1)}
Outer 5-fold x N_SEEDS, inner 3-fold, selection by inner C-index.
"""
import sys, time, os
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P

N_SEEDS = 2
N_BOOT = 1000
cidx = P._cidx


# ---- small Cox-loss MLP (numpy; deterministic) ---------------------------
def cox_grad(eta, e, t):
    """Gradient of the mean negative Breslow partial log-likelihood w.r.t. eta."""
    o = np.argsort(-t, kind="stable")
    w = np.exp(eta - eta.max())
    cs = np.cumsum(w[o])                      # risk-set sums, descending time
    S = np.empty_like(cs); S[o] = cs
    # ties: use the risk set of the last tied subject
    ut, inv = np.unique(t, return_inverse=True)
    S = pd.Series(S).groupby(inv).transform("max").values
    a = np.where(e, 1.0 / S, 0.0)
    oa = np.argsort(t, kind="stable")
    ca = np.cumsum(a[oa]); A = np.empty_like(ca); A[oa] = ca
    A = pd.Series(A).groupby(inv).transform("max").values
    return (w * A - e) / max(e.sum(), 1)


class CoxMLP:
    def __init__(self, hidden, wd, epochs=300, lr=0.01, seed=0):
        self.h, self.wd, self.ep, self.lr, self.seed = hidden, wd, epochs, lr, seed

    def fit(self, X, e, t):
        r = np.random.default_rng(self.seed)
        p = X.shape[1]
        W1 = r.normal(0, 1 / np.sqrt(p), (p, self.h)); b1 = np.zeros(self.h)
        w2 = r.normal(0, 1 / np.sqrt(self.h), self.h)
        par = [W1, b1, w2]; m = [np.zeros_like(x) for x in par]; v = [np.zeros_like(x) for x in par]
        for k in range(1, self.ep + 1):
            H = np.tanh(X @ par[0] + par[1]); eta = H @ par[2]
            g = cox_grad(eta, e, t)
            gw2 = H.T @ g + self.wd * par[2]
            gH = np.outer(g, par[2]) * (1 - H ** 2)
            grads = [X.T @ gH + self.wd * par[0], gH.sum(0), gw2]
            for i in range(3):
                m[i] = 0.9 * m[i] + 0.1 * grads[i]; v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
                par[i] = par[i] - self.lr * (m[i] / (1 - 0.9 ** k)) / (np.sqrt(v[i] / (1 - 0.999 ** k)) + 1e-8)
        self.par = par
        return self

    def predict(self, X):
        return np.tanh(X @ self.par[0] + self.par[1]) @ self.par[2]


# ---- model classes: each returns {config: validation risk} ----------------
def prep(Xtr, Xte):
    imp = SimpleImputer(strategy="median").fit(Xtr)
    sca = StandardScaler().fit(imp.transform(Xtr))
    return sca.transform(imp.transform(Xtr)), sca.transform(imp.transform(Xte))


def predict_configs(model, Xtr, etr, ttr, Xte, configs=None):
    """Fit on train, return {config: risk on test} for the requested configs
    (all grid configs when configs is None)."""
    Xtr, Xte = prep(Xtr, Xte)
    y = Surv.from_arrays(etr, ttr)
    out = {}
    if model == "ridge":
        for a in (configs or P.RIDGE_ALPHAS):
            out[a] = CoxPHSurvivalAnalysis(alpha=a).fit(Xtr, y).predict(Xte)
    elif model == "rsf":
        for leaf in (configs or [5, 15, 40]):
            out[leaf] = RandomSurvivalForest(n_estimators=300, min_samples_leaf=leaf, max_features="sqrt",
                                             low_memory=True, random_state=0, n_jobs=1).fit(Xtr, y).predict(Xte)
    elif model == "gbs":
        want = configs or [(d, n) for d in (1, 2) for n in (50, 100, 200)]
        for d in sorted({c[0] for c in want}):
            ns = sorted(n for dd, n in want if dd == d)
            g = GradientBoostingSurvivalAnalysis(loss="coxph", learning_rate=0.05, n_estimators=max(ns),
                                                 max_depth=d, subsample=0.8, random_state=0).fit(Xtr, y)
            for k, pred in enumerate(g.staged_predict(Xte), 1):
                if k in ns:
                    out[(d, k)] = pred.copy()
    elif model == "mlp":
        for h, wd in (configs or [(4, .01), (4, .1), (16, .01), (16, .1)]):
            out[(h, wd)] = CoxMLP(h, wd).fit(Xtr, etr.astype(float), ttr).predict(Xte)
    return out


def oof(model, X, e, t, seed):
    n = len(X)
    fold = np.random.default_rng(seed).permutation(n) % 5          # same folds for every model and arm
    risk = np.zeros(n)
    for k in range(5):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        ifold = np.random.default_rng(seed + 1 + k).permutation(len(tr)) % 3
        sc = {}
        for j in range(3):
            itr, ite = tr[ifold != j], tr[ifold == j]
            for c, r in predict_configs(model, X[itr], e[itr], t[itr], X[ite]).items():
                sc.setdefault(c, []).append(cidx(e[ite], t[ite], r))
        best = max(sc, key=lambda c: np.mean(sc[c]))
        risk[te] = predict_configs(model, X[tr], e[tr], t[tr], X[te], [best])[best]
    return risk


def boot_delta(e, t, Ra, Rb, rng):
    """Seed-averaged paired bootstrap of C(Ra) - C(Rb) on fixed predictions."""
    b = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(e), len(e))
        if e[i].sum() < 10:
            continue
        b.append(np.mean([cidx(e[i], t[i], Ra[s][i]) - cidx(e[i], t[i], Rb[s][i]) for s in range(len(Ra))]))
    b = np.array(b)
    return np.percentile(b, 2.5), np.percentile(b, 97.5), min(1.0, 2 * min(np.mean(b <= 0), np.mean(b >= 0)))


if __name__ == "__main__":
    part, nparts, outfile = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    models = sys.argv[4].split(",") if len(sys.argv) > 4 else ["ridge", "rsf", "gbs", "mlp"]
    data, blocks, bench = P.load_ppmi(verbose=False)
    jobs = [(oc, ol, m) for oc, ol in P.OUTCOMES for m in blocks]
    rows = []
    for ji, (oc, olab, mlab) in enumerate(jobs):
        if ji % nparts != part:
            continue
        d = data.copy(); d["time"], d["ev"] = d["time_" + oc], d["ev_" + oc]
        d = d.dropna(subset=["time", "ev"] + bench); d = d[d.time > 0]
        d = d[d[blocks[mlab]].notna().all(axis=1)]
        e, t = d.ev.astype(bool).values, d.time.values
        Xb, Xm = d[bench].values.astype(float), d[bench + blocks[mlab]].values.astype(float)
        rng = np.random.default_rng(42)
        ridge_bench = None
        for model in models:
            t0 = time.time()
            Rb = [oof(model, Xb, e, t, s) for s in range(N_SEEDS)]
            Rm = [oof(model, Xm, e, t, s) for s in range(N_SEEDS)]
            if model == "ridge":
                ridge_bench = Rb
            cb = np.mean([cidx(e, t, r) for r in Rb]); cm = np.mean([cidx(e, t, r) for r in Rm])
            lo, hi, p = boot_delta(e, t, Rm, Rb, rng)
            row = dict(outcome=olab, modality=mlab, model=model, n=len(d), events=int(e.sum()),
                       bench=cb, mod=cm, delta=cm - cb, lo=lo, hi=hi, p=p)
            if ridge_bench is not None and model != "ridge":
                # does this model class beat the ridge-Cox clinical benchmark?
                l2, h2, p2 = boot_delta(e, t, Rb, ridge_bench, rng)       # same clinical features
                l3, h3, p3 = boot_delta(e, t, Rm, ridge_bench, rng)       # complex model + modality
                rr = np.mean([cidx(e, t, r) for r in ridge_bench])
                row.update(vs_ridge_bench=cb - rr, vr_lo=l2, vr_hi=h2, vr_p=p2,
                           full_vs_ridge_bench=cm - rr, fr_lo=l3, fr_hi=h3, fr_p=p3)
            rows.append(row)
            pd.DataFrame(rows).to_csv(outfile, index=False)
            print("%-16s %-11s %-5s n=%4d ev=%3d bench=%.3f +mod=%.3f delta=%+.4f (%+.4f,%+.4f) p=%.3f  [%ds]" %
                  (olab, mlab, model, len(d), e.sum(), cb, cm, cm - cb, lo, hi, p, time.time() - t0), flush=True)
