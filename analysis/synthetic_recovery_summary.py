"""Combine the synthetic-recovery parts (syn0.csv, syn1.csv) and summarise recovered gain
by signal shape, strength and model."""
import pandas as pd, numpy as np
S=pd.concat([pd.read_csv('syn0.csv',keep_default_na=False),pd.read_csv('syn1.csv',keep_default_na=False)]); print(len(S))
S['det']=S.lo>0
pd.set_option('display.width',220)
g=S.groupby(['shape','gamma'])
print('oracle gain / events'); print(g.agg(oracle=('oracle_gain','mean'),events=('events','mean')).round(3).to_string())
print('\nmean delta'); print(S.pivot_table(index=['shape','gamma'],columns='model',values='delta',aggfunc='mean').round(4).to_string())
print('\nsd delta'); print(S.pivot_table(index=['shape','gamma'],columns='model',values='delta',aggfunc='std').round(4).to_string())
print('\nmin delta'); print(S.pivot_table(index=['shape','gamma'],columns='model',values='delta',aggfunc='min').round(4).to_string())
print('\nmax delta'); print(S.pivot_table(index=['shape','gamma'],columns='model',values='delta',aggfunc='max').round(4).to_string())
print('\ndetected (lower CI > 0) of 5'); print(S.pivot_table(index=['shape','gamma'],columns='model',values='det',aggfunc='sum').to_string())
print('\nnull: sig negative (hi<0) count'); print(S[S['shape']=='null'].assign(neg=lambda d:d.hi<0).groupby('model').neg.sum())
print('\nbench C mean'); print(S.pivot_table(index=['shape','gamma'],columns='model',values='bench',aggfunc='mean').round(3).to_string())
S.to_csv('synthetic_recovery_results.csv',index=False)
