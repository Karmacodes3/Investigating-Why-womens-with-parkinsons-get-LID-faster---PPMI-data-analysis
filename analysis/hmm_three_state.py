"""
THREE-STATE LATENT MODEL OF DYSKINESIA   (plan fixed 17 Nov 2026, before fitting)

Motivation: the two-state model under-predicted examiner agreement at first
reports that later revert (28% vs 40% observed). Hypothesis: a mild/intermittent
state is being forced into "no dyskinesia".

  states        1 none -> 2 early -> 3 established (chain: 1<->2<->3); all start in 1
  transitions   onset 1->2 piecewise constant on 0-2, 2-5, 5+ years; 2->1, 2->3,
                3->2 constant
  indicators    patient report, 3 levels: none / low (positive, item 4.1 <= 1) /
                high (item 4.1 >= 2); examiner saw dyskinesia (yes/no).
                Free emission probabilities per state; errors independent given state.
  covariate     levodopa dose cut >= 10% since the previous visit, acting on the
                two improvement transitions (2->1, 3->2) with one coefficient
Pre-specified checks:
  1 identifiability over 40 random starts
  2 fit against a two-state model given the SAME three-level report (AIC, BIC)
  3 the failed check: examiner-positive share at first reports that revert / are confirmed
  4 the eight summary statistics used before
  5 bootstrap intervals (100 resamples)
  6 what a reverting first report is, under the fitted model
  7 prediction ceiling recomputed from the fitted model
"""
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scipy.linalg import expm
from scipy.optimize import minimize
warnings.filterwarnings("ignore")
BANDS = [0.0, 2.0, 5.0, np.inf]

data, blocks, bench = P.load_ppmi(verbose=False)
p4, p3, led = P._read("MDS-UPDRS_Part_IV"), P._read("MDS-UPDRS_Part_III"), P._read("LEDD_Concomitant_Medication_Log")
ls = data.ls.dropna()
for c in ["NP4WDYSK", "NP4DYSKI"]:
    p4[c] = pd.to_numeric(p4[c], errors="coerce"); p4.loc[p4[c] > 4, c] = np.nan
p4["dt"] = P._dt(p4.INFODT)
v = p4[p4.PATNO.isin(ls.index) & p4.dt.notna() & p4[["NP4WDYSK", "NP4DYSKI"]].notna().any(axis=1)].copy()
v["t"] = (v.dt - v.PATNO.map(ls)).dt.days / 365.25
v = v[v.t > 0]
pos = (v.NP4WDYSK.fillna(0) > 0) | (v.NP4DYSKI.fillna(0) > 0)
v["y1"] = np.where(v.NP4WDYSK.fillna(0) >= 2, 2, np.where(pos, 1, 0))
v = v.groupby(["PATNO", "dt"], as_index=False).agg(t=("t", "first"), y1=("y1", "max"))
p3["dy"] = pd.to_numeric(p3.DYSKPRES, errors="coerce"); p3["dt"] = P._dt(p3.INFODT)
ex = p3[p3.dy.isin([0, 1])].groupby(["PATNO", "dt"]).dy.max().rename("y2").reset_index()
v = v.merge(ex, on=["PATNO", "dt"], how="left").sort_values(["PATNO", "t"]).reset_index(drop=True)

# levodopa dose at each visit (pipeline rules) and the dose-cut flag
led["start"], led["stop"] = P._dt(led.STARTDT), P._dt(led.STOPDT)
nm = led.LEDTRT.fillna("")
led["is_ld"] = nm.str.contains(P.LD_PATTERN) & ~nm.str.fullmatch(r"\s*carbidopa\s*", case=False)
led["factor"] = pd.to_numeric(led.LEDD.fillna("").str.extract(r"LD\s*x\s*([0-9.]+)")[0], errors="coerce")
strength = (pd.to_numeric(led.LEDDSTRMG, errors="coerce") * pd.to_numeric(led.LEDDOSE, errors="coerce") *
            pd.to_numeric(led.LEDDOSFRQ, errors="coerce"))
combo = led.factor.notna() & nm.str.contains(P.COMBO_PATTERN)
led["ld_mg"] = np.where(combo, strength, np.where(led.is_ld & led.factor.isna(), pd.to_numeric(led.LEDD, errors="coerce"), np.nan))
ent = {k: g[["start", "stop", "ld_mg"]].values for k, g in led[led.start.notna() & led.ld_mg.notna()].groupby("PATNO")}
def ld_dose(pt, when):
    when = when + pd.Timedelta(days=14)   # [FIX-10] mid-month: month-resolution stop/start dates double-count on the 1st at changeovers
    return sum(r[2] for r in ent.get(pt, []) if r[0] <= when and (pd.isna(r[1]) or r[1] >= when))
v["ld"] = [ld_dose(a, b) for a, b in zip(v.PATNO, v.dt)]
prev = v.groupby("PATNO").ld.shift(1)
first_ref = pd.Series([ld_dose(a, ls[a] + pd.Timedelta(days=45)) for a in v.PATNO], index=v.index)
ref = prev.fillna(first_ref)
v["cut"] = ((ref > 0) & (v.ld < 0.9 * ref)).astype(int)


def pack(df):
    n = df.PATNO.nunique(); L = df.groupby("PATNO").size().max()
    T = np.full((n, L), np.nan); Y1 = np.zeros((n, L), int); Y2 = np.full((n, L), np.nan); Z = np.zeros((n, L), int)
    for k, (_, g) in enumerate(df.groupby("PATNO", sort=False)):
        m = len(g); T[k, :m] = g.t.values; Y1[k, :m] = g.y1.values; Y2[k, :m] = g.y2.values; Z[k, :m] = g.cut.values
    pv = np.concatenate([np.zeros((n, 1)), T[:, :-1]], axis=1)
    D = np.stack([np.clip(np.minimum(T, BANDS[b + 1]) - np.maximum(pv, BANDS[b]), 0, None) for b in range(3)], axis=2)
    Mo = np.rint(np.nan_to_num(D) * 12).astype(int)
    return dict(T=T, Y1=Y1, Y2=Y2, Z=Z, Mo=Mo, M=~np.isnan(T), n=n, L=L, mmax=int(Mo.max()))


def unpack(th, K, cov):
    q12 = np.exp(th[0:3]); k = 3
    if K == 2: q21 = np.exp(th[k]); q23 = q32 = 0.0; k += 1
    else: q21, q23, q32 = np.exp(th[k:k + 3]); k += 3
    beta = th[k] if cov else 0.0; k += int(cov)
    a = th[k:k + 2 * K].reshape(K, 2); k += 2 * K
    e = np.exp(np.column_stack([np.zeros(K), a])); E1 = e / e.sum(1, keepdims=True)          # K x 3 report levels
    E2 = 1 / (1 + np.exp(-th[k:k + K]))                                                      # examiner positive, per state
    return dict(q12=q12, q21=q21, q23=q23, q32=q32, beta=beta, E1=E1, E2=E2, K=K)


def gen(pr, b, z):
    K = pr["K"]; m = np.exp(pr["beta"] * z); Q = np.zeros((K, K))
    Q[0, 1] = pr["q12"][b]; Q[1, 0] = pr["q21"] * m
    if K == 3: Q[1, 2] = pr["q23"]; Q[2, 1] = pr["q32"] * m
    Q[np.arange(K), np.arange(K)] = -Q.sum(1)
    return Q


def tables(pr, mmax):
    """PT[b][z][m] = transition matrix over m months in time band b with dose-cut flag z"""
    K = pr["K"]; PT = np.empty((3, 2, mmax + 1, K, K))
    for b in range(3):
        for z in (0, 1):
            P1 = expm(gen(pr, b, z) / 12.0); cur = np.eye(K)
            for m in range(mmax + 1):
                PT[b, z, m] = cur; cur = cur @ P1
    return PT


def step_P(PT, X, l):
    z = X["Z"][:, l]; mo = X["Mo"][:, l]
    Pm = PT[0, z, mo[:, 0]]
    for b in (1, 2):
        Pm = np.einsum("nij,njk->nik", Pm, PT[b, z, mo[:, b]])
    return Pm


def negll(th, X, K, cov, w=None):
    pr = unpack(th, K, cov); PT = tables(pr, X["mmax"])
    al = np.zeros((X["n"], K)); al[:, 0] = 1.0; ll = np.zeros(X["n"])
    for l in range(X["L"]):
        m = X["M"][:, l]
        if not m.any(): break
        a2 = np.einsum("ni,nij->nj", al, step_P(PT, X, l))
        em = pr["E1"][:, X["Y1"][:, l]].T
        y2 = X["Y2"][:, l]; o = ~np.isnan(y2)
        em = em * np.where(o[:, None], np.where((y2 == 1)[:, None], pr["E2"][None, :], 1 - pr["E2"][None, :]), 1.0)
        a2 = a2 * em; c = np.maximum(a2.sum(1), 1e-300)
        al = np.where(m[:, None], a2 / c[:, None], al); ll += np.where(m, np.log(c), 0.0)
    return -(ll if w is None else ll * w).sum()


def npar(K, cov): return 3 + (1 if K == 2 else 3) + int(cov) + 3 * K


def fit(X, K, cov, starts=1, seed=0, x0=None, w=None):
    rng = np.random.default_rng(seed); best = None; fs = []
    nt = 4 if K == 2 else 6
    bounds = [(-9, 3)] * nt + [(-4, 4)] * int(cov) + [(-9, 9)] * (3 * K)
    for s in range(starts):
        if x0 is not None and s == 0: th0 = x0
        else:
            em1 = np.array([[-3.5, -6], [0.5, -2], [1.5, 1.0]][:K]) + rng.normal(0, 1, (K, 2))
            em2 = np.array([-4.0, -0.5, 1.0][:K]) + rng.normal(0, 1, K)
            th0 = np.concatenate([np.log(rng.uniform(.03, .3, nt)), [0.0] * int(cov), em1.ravel(), em2])
        r = minimize(negll, th0, args=(X, K, cov, w), method="L-BFGS-B", bounds=bounds, options=dict(maxiter=400))
        fs.append(r.fun)
        if best is None or r.fun < best.fun: best = r
    return best, np.array(fs)


def simulate(pr, X, rng):
    K = pr["K"]; PT = tables(pr, X["mmax"]); n, L = X["n"], X["L"]
    S = np.zeros((n, L), int); st = np.zeros(n, int)
    for l in range(L):
        Pm = step_P(PT, X, l); cum = Pm[np.arange(n), st].cumsum(1)
        st = (rng.random(n)[:, None] > cum).sum(1).clip(0, K - 1); S[:, l] = st
    c1 = pr["E1"][S].cumsum(2); Y1 = (rng.random((n, L))[:, :, None] > c1).sum(2).clip(0, 2)
    Y2 = (rng.random((n, L)) < pr["E2"][S]).astype(float); Y2[np.isnan(X["Y2"])] = np.nan
    return S, Y1, Y2


def stats(Y1, Y2, X, S=None):
    M, T = X["M"], X["T"]
    ever = fn = fr = npos = rev = 0; ex_tr, ex_cf, attr = [], [], []
    for k in range(X["n"]):
        m = M[k]; s = Y1[k, m] > 0; y2 = Y2[k, m]; i = np.where(s)[0]
        if len(i):
            ever += 1
            if i[0] < len(s) - 1:
                fn += 1; r = not s[i[0] + 1]; fr += r
                if not np.isnan(y2[i[0]]): (ex_tr if r else ex_cf).append(y2[i[0]])
                if r and S is not None: attr.append((S[k, m][i[0]], S[k, m][i[0] + 1]))
        npos += s[:-1].sum(); rev += (s[:-1] & ~s[1:]).sum()
    o = M & ~np.isnan(Y2)
    out = dict(ever_positive=ever / X["n"], first_positive_reverts=fr / max(fn, 1), any_positive_reverts=rev / max(npos, 1),
               examiner_pos_at_first_report_that_reverts=np.mean(ex_tr), examiner_pos_at_first_report_confirmed=np.mean(ex_cf),
               examiner_pos_given_report_pos=np.mean(Y2[o & (Y1 > 0)]), examiner_pos_given_report_neg=np.mean(Y2[o & (Y1 == 0)]),
               high_report_share_of_positive=np.mean(Y1[M & (Y1 > 0)] == 2))
    for a, b in [(0, 2), (2, 5), (5, 99)]:
        out["report_pos_%d_%dy" % (a, b)] = np.mean(Y1[M & (T > a) & (T <= b)] > 0)
    return out, attr


def describe(pr):
    K = pr["K"]; names = ["none", "early", "established"][:K] if K == 3 else ["none", "dyskinesia"]
    s = "   onset/yr %.3f, %.3f, %.3f | 2->1 %.3f" % (*pr["q12"], pr["q21"])
    if K == 3: s += " | 2->3 %.3f | 3->2 %.3f" % (pr["q23"], pr["q32"])
    if pr["beta"]: s += " | dose-cut rate ratio %.2f" % np.exp(pr["beta"])
    print(s)
    for k in range(K):
        print("   state %-11s report none/low/high %.3f / %.3f / %.3f | examiner positive %.3f" % (names[k], *pr["E1"][k], pr["E2"][k]))


if __name__ == "__main__":
    X = pack(v)
    print("patients %d, visits %d | report levels:" % (X["n"], len(v)), v.y1.value_counts().sort_index().to_dict(),
          "| intervals with a levodopa cut: %d (%.1f%%)" % (v.cut.sum(), 100 * v.cut.mean()))
    N = X["M"].sum()
    res = {}
    for K, cov, st in [(2, False, 15), (3, False, 40), (3, True, 40)]:
        b, fs = fit(X, K, cov, starts=st, seed=K * 10 + cov)
        k = npar(K, cov); res[(K, cov)] = b
        print("\n%d-state%s: -logL %.1f | params %d | AIC %.1f | BIC %.1f | starts within 0.5 of best: %d of %d (within 5: %d)" %
              (K, " + dose cut" if cov else "", b.fun, k, 2 * b.fun + 2 * k, 2 * b.fun + k * np.log(X["n"]), (fs < fs.min() + 0.5).sum(), st, (fs < fs.min() + 5).sum()), flush=True)
        describe(unpack(b.x, K, cov))
    np.save("hmm3_theta.npy", res[(3, True)].x)

    rng = np.random.default_rng(42)
    obs, _ = stats(X["Y1"], X["Y2"], X)
    cols = {"observed": pd.Series(obs)}
    for (K, cov), lab in [((2, False), "2-state"), ((3, False), "3-state"), ((3, True), "3-state+cut")]:
        pr = unpack(res[(K, cov)].x, K, cov); sims, at = [], []
        for _ in range(200):
            S, Y1, Y2 = simulate(pr, X, rng); s_, a_ = stats(Y1, Y2, X, S); sims.append(s_); at += a_
        sm = pd.DataFrame(sims); cols[lab] = sm.mean(); cols[lab + " lo"] = sm.quantile(.025); cols[lab + " hi"] = sm.quantile(.975)
        at = np.array(at)
        if K == 3:
            a0, a1 = at[:, 0], at[:, 1]
            print("\n%s: a first report that reverts is -- no dyskinesia at the report %.0f%% | early state, still present at next visit (missed) %.0f%% | early state, truly gone at next visit %.0f%% | established at the report %.0f%%"
                  % (lab, 100 * np.mean(a0 == 0), 100 * np.mean((a0 == 1) & (a1 >= 1)), 100 * np.mean((a0 == 1) & (a1 == 0)), 100 * np.mean(a0 == 2)))
    chk = pd.DataFrame(cols); pd.set_option("display.width", 250)
    print("\nFIT CHECK (observed vs mean of 200 simulations; lo/hi = 95% simulation range)")
    print(chk.round(3).to_string()); chk.to_csv("hmm3_fit_check.csv")
