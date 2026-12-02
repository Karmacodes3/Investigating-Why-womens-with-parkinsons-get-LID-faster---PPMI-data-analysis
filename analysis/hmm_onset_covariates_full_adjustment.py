"""
DOES THE EARLY FEMALE EXCESS SURVIVE ADJUSTMENT FOR DOSE PER KG?  (plan fixed 17 Nov 2026)

Three-state model, measurement and all other transitions shared between sexes.
Covariates act on the ONSET rate (none -> early) as rate ratios.
Complete cases for weight and initial dose; continuous covariates winsorised at
the 1st/99th percentile and standardised.
  A  female
  B  female + initial LEDD per kg
  C  female + initial LEDD per kg + weight + age at levodopa start
  D  C, with the female effect split: first 2 years vs later
  E  C, replacing initial dose with CURRENT levodopa mg/kg (dose at the previous
     visit, so it precedes the interval; time-varying)
  F  E, with the female effect split: first 2 years vs later
Wald intervals from a numerical Hessian; likelihood-ratio tests for the female terms.
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hmm_three_state as H
from scipy.optimize import minimize
from scipy.stats import chi2

v = H.v.copy()
cov = H.data[["female", "mgkg0", "wgt", "age", "np3", "t_to_ld"]].dropna()
v = v[v.PATNO.isin(cov.index)].copy()
wz = lambda s: s.clip(s.quantile(.01), s.quantile(.99))
z = lambda s: (s - s.mean()) / s.std()
cz = cov.copy()
for c in ["mgkg0", "wgt", "age", "np3", "t_to_ld"]: cz[c] = z(wz(cov[c]))
prev_ld = v.groupby("PATNO").ld.shift(1)
first_ld = pd.Series([H.ld_dose(a, H.ls[a] + pd.Timedelta(days=45)) for a in v.PATNO], index=v.index)
v["cur_mgkg"] = prev_ld.fillna(first_ld) / cov.wgt.reindex(v.PATNO).values
v["cur_mgkg"] = z(wz(v.cur_mgkg))
X = H.pack(v)
ids = v.PATNO.drop_duplicates().values
n, L = X["n"], X["L"]
FEM = cz.female.reindex(ids).values
BASE = {c: cz[c].reindex(ids).values for c in ["mgkg0", "wgt", "age", "np3", "t_to_ld"]}
CUR = np.zeros((n, L))
for k, (_, g) in enumerate(v.groupby("PATNO", sort=False)): CUR[k, :len(g)] = g.cur_mgkg.values
# intervals: duration (years) in each band; flat index of those with time in the band
prevT = np.concatenate([np.zeros((n, 1)), X["T"][:, :-1]], axis=1)
D = np.nan_to_num(np.stack([np.clip(np.minimum(X["T"], H.BANDS[b + 1]) - np.maximum(prevT, H.BANDS[b]), 0, None) for b in range(3)], axis=2))
IDX = [np.where((D[:, :, b] > 0) & X["M"]) for b in range(3)]

MODELS = {"G": ["female", "mgkg0", "wgt", "age", "np3", "t_to_ld"], "H": ["female_early", "female_late", "mgkg0", "wgt", "age", "np3", "t_to_ld"],
          "A": ["female"], "B": ["female", "mgkg0"], "C": ["female", "mgkg0", "wgt", "age"],
          "D": ["female_early", "female_late", "mgkg0", "wgt", "age"],
          "E": ["female", "cur_mgkg", "wgt", "age"], "F": ["female_early", "female_late", "cur_mgkg", "wgt", "age"]}
NULLS = {"G": ["mgkg0", "wgt", "age", "np3", "t_to_ld"], "A": [], "B": ["mgkg0"], "C": ["mgkg0", "wgt", "age"], "E": ["cur_mgkg", "wgt", "age"]}


def lin(terms, g, b):
    """log rate ratio on onset for every (patient, visit) in band b"""
    out = np.zeros((n, L))
    for t, c in zip(terms, g):
        if t == "female": out += c * FEM[:, None]
        elif t == "female_early": out += c * FEM[:, None] * (b == 0)
        elif t == "female_late": out += c * FEM[:, None] * (b > 0)
        elif t == "cur_mgkg": out += c * CUR
        else: out += c * BASE[t][:, None]
    return out


def negll(th, terms):
    pr = H.unpack(th[:15], 3, False); g = th[15:]
    PT = np.broadcast_to(np.eye(3), (n, L, 3, 3, 3)).copy()             # [patient, visit, band]
    for b in range(3):
        i, j = IDX[b]; m = np.exp(lin(terms, g, b)[i, j]); d = D[i, j, b]
        Q = np.zeros((len(i), 3, 3)); a = pr["q12"][b] * m
        Q[:, 0, 0] = -a; Q[:, 0, 1] = a
        Q[:, 1, 0] = pr["q21"]; Q[:, 1, 2] = pr["q23"]; Q[:, 1, 1] = -(pr["q21"] + pr["q23"])
        Q[:, 2, 1] = pr["q32"]; Q[:, 2, 2] = -pr["q32"]
        lam, V = np.linalg.eig(Q); Vi = np.linalg.inv(V)
        PT[i, j, b] = np.real(np.einsum("nij,nj,njk->nik", V, np.exp(lam * d[:, None]), Vi))
    al = np.zeros((n, 3)); al[:, 0] = 1.0; ll = 0.0
    for l in range(L):
        mk = X["M"][:, l]
        if not mk.any(): break
        Pm = np.einsum("nij,njk,nkl->nil", PT[:, l, 0], PT[:, l, 1], PT[:, l, 2])
        a2 = np.einsum("ni,nij->nj", al, Pm)
        em = pr["E1"][:, X["Y1"][:, l]].T; y2 = X["Y2"][:, l]; o = ~np.isnan(y2)
        em = em * np.where(o[:, None], np.where((y2 == 1)[:, None], pr["E2"][None, :], 1 - pr["E2"][None, :]), 1.0)
        a2 = a2 * em; c = np.maximum(a2.sum(1), 1e-300)
        al = np.where(mk[:, None], a2 / c[:, None], al); ll += np.log(c[mk]).sum()
    return -ll


def fit(terms, x0):
    th0 = np.concatenate([x0[:15], np.zeros(len(terms))])
    return minimize(negll, th0, args=(terms,), method="L-BFGS-B", bounds=[(-9, 3)] * 6 + [(-9, 9)] * 9 + [(-3, 3)] * len(terms),
                    options=dict(maxiter=300))


def wald(r, terms):
    k = len(terms); idx = np.arange(15, 15 + k); h = 1e-3; Hm = np.zeros((k, k)); x = r.x
    f = lambda dv: negll(np.concatenate([x[:15], x[15:] + dv]), terms)
    f0 = f(np.zeros(k))
    for a in range(k):
        for b_ in range(a, k):
            ea, eb = np.eye(k)[a] * h, np.eye(k)[b_] * h
            Hm[a, b_] = Hm[b_, a] = (f(ea + eb) - f(ea - eb) - f(-ea + eb) + f(-ea - eb)) / (4 * h * h)
    return np.sqrt(np.diag(np.linalg.inv(Hm)))          # conditional on the other 15 parameters: slightly too narrow


if __name__ == "__main__":
    which = sys.argv[1].split(",")
    print("complete cases: %d patients (%d women), %d visits" % (n, int(FEM.sum()), X["M"].sum()), flush=True)
    b0, _ = H.fit(X, 3, False, starts=4, seed=30)
    print("no-covariate model on this subset: -logL %.2f" % b0.fun, flush=True)
    rows = []
    for name in which:
        terms = MODELS[name]; r = fit(terms, b0.x); se = wald(r, terms)
        line = "%s  -logL %.2f | " % (name, r.fun)
        for t, c, s in zip(terms, r.x[15:], se):
            line += "%s %.2f (%.2f, %.2f)  " % (t, np.exp(c), np.exp(c - 1.96 * s), np.exp(c + 1.96 * s))
            rows.append(dict(model=name, term=t, rate_ratio=np.exp(c), lo=np.exp(c - 1.96 * s), hi=np.exp(c + 1.96 * s), negll=r.fun))
        print(line, flush=True)
        if name in NULLS:
            r0 = fit(NULLS[name], b0.x); lr = 2 * (r0.fun - r.fun)
            print("   female term in %s: LR %.2f, p = %.4f" % (name, lr, chi2.sf(lr, 1)), flush=True)
            rows.append(dict(model=name, term="LR test female", rate_ratio=lr, lo=np.nan, hi=chi2.sf(lr, 1), negll=r0.fun))
        pd.DataFrame(rows).to_csv("hmm_cov_%s.csv" % sys.argv[1].replace(",", ""), index=False)
