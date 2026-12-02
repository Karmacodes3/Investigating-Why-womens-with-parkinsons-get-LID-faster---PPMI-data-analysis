import os
import numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import hmm_two_state as H
X=H.pack(H.v); best,_=H.fit(X,starts=5); par=H.unpack(best.x,{})
def ex_rate(Y1,Y2,M):
    tr=[];cf=[]
    for k in range(len(Y1)):
        m=M[k]; s=Y1[k,m]==1; y2=Y2[k,m]; i=np.where(s)[0]
        if len(i) and i[0]<len(s)-1 and not np.isnan(y2[i[0]]):
            (cf if s[i[0]+1] else tr).append(y2[i[0]])
    return np.mean(tr),np.mean(cf),len(tr),len(cf)
print('observed  : examiner positive at a first report that later reverts %.3f | that is confirmed %.3f (n=%d, %d)'%ex_rate(X['Y1'],X['Y2'],X['M']))
rng=np.random.default_rng(3); r=[]
for _ in range(300):
    S,Y1,Y2=H.simulate(par,X,rng); r.append(ex_rate(Y1,Y2,X['M'])[:2])
r=np.array(r); print('model     : reverts %.3f (%.3f, %.3f) | confirmed %.3f (%.3f, %.3f)'%(r[:,0].mean(),*np.percentile(r[:,0],[2.5,97.5]),r[:,1].mean(),*np.percentile(r[:,1],[2.5,97.5])))
