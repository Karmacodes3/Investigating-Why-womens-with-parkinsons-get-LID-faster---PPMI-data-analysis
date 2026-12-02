"""Validation step 1 of 3: export identical data for the Python and R (msm) fits.
Visit times are rounded to whole months (PPMI dates are month-resolution) and each patient
gets a pseudo-observation at levodopa start (true state 1; patient report = none), so both
programs fit exactly the same likelihood.
Writes val_data.pkl (Python) and msm_val.csv (R)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import hmm_three_state as H

v = H.v[["PATNO", "t", "y1", "y2"]].copy()
v["t"] = np.round(v.t * 12) / 12
v = v[v.t > 0].sort_values(["PATNO", "t"]).drop_duplicates(["PATNO", "t"], keep="last")
z = v.drop_duplicates("PATNO")[["PATNO"]].copy(); z["t"] = 0.0; z["y1"] = 0; z["y2"] = np.nan
d = pd.concat([z, v]).sort_values(["PATNO", "t"], kind="stable").reset_index(drop=True)
d.to_pickle("val_data.pkl")
r = d.copy(); r["y1"] = r.y1 + 1; r["y2"] = r.y2 + 1; r["tstate"] = np.where(r.t == 0, 1, np.nan)
r.to_csv("msm_val.csv", index=False)
print(d.shape, d.PATNO.nunique(), "pseudo rows", int((d.t == 0).sum()))
