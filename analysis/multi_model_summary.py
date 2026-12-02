"""Combine the multi-model arm parts (ml_part0.csv, ml_part1.csv), apply FDR within model
class and summarise deltas and comparisons with ridge Cox."""
import pandas as pd, numpy as np
from statsmodels.stats.multitest import multipletests
R=pd.concat([pd.read_csv('ml_part0.csv'),pd.read_csv('ml_part1.csv')]); print(len(R))
R['q']=np.nan
for m,g in R.groupby('model'): R.loc[g.index.intersection(R.index[R.model==m]),'q']=np.nan
R=R.reset_index(drop=True)
for m in R.model.unique():
    i=R.index[R.model==m]; R.loc[i,'q']=multipletests(R.loc[i,'p'],method='fdr_bh')[1]
pd.set_option('display.width',250)
print(R.pivot_table(index=['outcome','modality'],columns='model',values='delta',sort=False).round(4).to_string())
print('\nbench C'); print(R.pivot_table(index=['outcome','modality'],columns='model',values='bench',sort=False).round(3).to_string())
print('\n+mod C'); print(R.pivot_table(index=['outcome','modality'],columns='model',values='mod',sort=False).round(3).to_string())
print('\nupper CI of delta'); print(R.pivot_table(index=['outcome','modality'],columns='model',values='hi',sort=False).round(4).to_string())
print('\nlower CI of delta'); print(R.pivot_table(index=['outcome','modality'],columns='model',values='lo',sort=False).round(4).to_string())
print('\npositive deltas:'); print(R[R.delta>0][['outcome','modality','model','n','events','delta','lo','hi','p','q']].round(4).to_string())
print('\nq<0.05:'); print(R[R.q<0.05][['outcome','modality','model','delta','lo','hi','p','q']].round(4).to_string())
M=R[R.model!='ridge']
print('\nML bench vs ridge bench (same clinical features)'); print(M.pivot_table(index=['outcome','modality'],columns='model',values='vs_ridge_bench',sort=False).round(4).to_string())
print('upper CI'); print(M.pivot_table(index=['outcome','modality'],columns='model',values='vr_hi',sort=False).round(4).to_string())
print('\nML+modality vs ridge bench'); print(M.pivot_table(index=['outcome','modality'],columns='model',values='full_vs_ridge_bench',sort=False).round(4).to_string())
print('upper CI'); print(M.pivot_table(index=['outcome','modality'],columns='model',values='fr_hi',sort=False).round(4).to_string())
print('lower CI'); print(M.pivot_table(index=['outcome','modality'],columns='model',values='fr_lo',sort=False).round(4).to_string())
print('any ML beats ridge bench (delta>0):'); print(M[(M.vs_ridge_bench>0)|(M.full_vs_ridge_bench>0)][['outcome','modality','model','vs_ridge_bench','vr_lo','vr_hi','full_vs_ridge_bench','fr_lo','fr_hi']].round(4).to_string())
R.to_csv('multi_model_results.csv',index=False)
