"""Three-state model with and without the levodopa dose-cut covariate on the improvement
transitions; likelihood-ratio test. Uses the mid-month dose reading ([FIX-10])."""
import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import hmm_three_state as H, numpy as np
from scipy.stats import chi2
X=H.pack(H.v); print("intervals with a levodopa cut after fix: %d (%.1f%%)"%(H.v.cut.sum(),100*H.v.cut.mean()), flush=True)
b0,_=H.fit(X,3,False,starts=6,seed=30); b1,_=H.fit(X,3,True,starts=6,seed=31)
pr=H.unpack(b1.x,3,True); lr=2*(b0.fun-b1.fun)
print("dose-cut rate ratio on improvement %.2f | LR %.2f p=%.3f"%(np.exp(pr["beta"]),lr,chi2.sf(lr,1)))
