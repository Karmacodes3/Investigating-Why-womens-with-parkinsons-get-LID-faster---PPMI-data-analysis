"""Validation step 2 of 3: fit the two- and three-state models in Python on the SAME
month-rounded data and single onset band that R msm uses (see msm_export.py and
msm_validation_fit.R)."""
import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import hmm_three_state as H, pandas as pd, numpy as np, time
d=pd.read_pickle('val_data.pkl'); d['cut']=0; d['y1']=d.y1.astype(int)
H.BANDS=[0.0,np.inf,np.inf,np.inf]
X=H.pack(d); print('max months',X['mmax'], flush=True)
for K in (2,3):
    t0=time.time(); b,fs=H.fit(X,K,False,starts=6,seed=5); pr=H.unpack(b.x,K,False)
    print('PYTHON K=%d  -logL %.3f  (%.0fs) starts within 0.01 of best: %d/6'%(K,b.fun,time.time()-t0,(fs<fs.min()+0.01).sum()))
    print('  onset %.4f  q21 %.4f'%(pr['q12'][0],pr['q21'])+('  q23 %.4f  q32 %.4f'%(pr['q23'],pr['q32']) if K==3 else ''))
    print('  report none/low/high by state:'); print(np.round(pr['E1'],4)); print('  examiner positive by state:',np.round(pr['E2'],4), flush=True)
