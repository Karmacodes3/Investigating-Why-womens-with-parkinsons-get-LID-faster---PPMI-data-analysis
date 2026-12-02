import os
import sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import outcome_definitions as A; P=A.P
D,v,bench=A.D.copy(),A.v,A.bench
rows={}
for pt,g in v[v.PATNO.isin(D.index)].groupby('PATNO'):
    t,pos=g.t.values,g.pos.values; i=np.where(pos)[0]; r={}
    j=np.where(pos[:-1]&pos[1:])[0]
    term = len(i)>0 and i[0]==len(t)-1          # first positive is the last visit
    # (a) terminal unconfirmed positive counted as an EVENT
    if len(j): r['time_susA'],r['ev_susA']=t[j[0]],1
    elif pos[-1]: r['time_susA'],r['ev_susA']=t[-1],1
    else: r['time_susA'],r['ev_susA']=t[-1],0
    r['unconf']=int((len(j)==0) and pos[-1])
    # transient: first positive reverts at the next visit; confirmed first positive -> censored then
    if len(i)==0: r['time_tr'],r['ev_tr']=t[-1],0
    elif term: r['time_tr'],r['ev_tr']=t[-2],0
    elif pos[i[0]+1]: r['time_tr'],r['ev_tr']=t[i[0]],0
    else: r['time_tr'],r['ev_tr']=t[i[0]],1
    # confirmed-at-first: first positive is immediately confirmed; transient first positive -> censored then
    if len(i)==0: r['time_cf'],r['ev_cf']=t[-1],0
    elif term: r['time_cf'],r['ev_cf']=t[-2],0
    elif pos[i[0]+1]: r['time_cf'],r['ev_cf']=t[i[0]],1
    else: r['time_cf'],r['ev_cf']=t[i[0]],0
    rows[pt]=r
D=D.join(pd.DataFrame.from_dict(rows,orient='index'))
X=D[bench].values.astype(float); rng=np.random.default_rng(1)
def run(name,sub,tc,ec):
    d=D[sub&(D[tc]>0)]; e,t=d[ec].astype(bool).values,d[tc].values; Xs=d[bench].values.astype(float)
    R=[P.out_of_fold_risk(Xs,e,t,s) for s in range(5)]
    ea,ta=d.ev_any.astype(bool).values,d.time_any.values; Ra=[P.out_of_fold_risk(Xs,ea,ta,s) for s in range(5)]
    c=np.mean([P._cidx(e,t,r) for r in R]); ca=np.mean([P._cidx(ea,ta,r) for r in Ra]); b=[]
    for _ in range(1000):
        i=rng.integers(0,len(d),len(d)); b.append(np.mean([P._cidx(e[i],t[i],R[s][i])-P._cidx(ea[i],ta[i],Ra[s][i]) for s in range(5)]))
    b=np.array(b); print('%-44s n=%3d ev=%3d C=%.3f | any on same pts C=%.3f | diff %+.3f (%+.3f, %+.3f) p=%.3f'%(name,len(d),e.sum(),c,ca,c-ca,*np.percentile(b,[2.5,97.5]),2*min((b<=0).mean(),(b>=0).mean())),flush=True)
al=pd.Series(True,index=D.index)
run('sustained (as pre-specified)',al,'time_sustained','ev_sustained')
run('sustained, unconfirmed last-visit = event',al,'time_susA','ev_susA')
run('sustained, unconfirmed patients excluded',D.unconf==0,'time_sustained','ev_sustained')
run('first positive confirmed at next visit',al,'time_cf','ev_cf')
run('TRANSIENT: first positive reverts next visit',al,'time_tr','ev_tr')
print('unconfirmed terminal positives in set:',int(D.unconf.sum()))
