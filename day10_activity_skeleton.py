"""
Day 10 Activity: Outliers Practice
Tasks:
1) Implement IQR-based outlier detection
2) Implement z-score detection
3) Compare strategies: no handling, IQR capping, log1p transform
"""
import cap
import numpy as np
import pandas as pd

# Sample heavy-tailed data
np.random.seed(10)
values = np.concatenate([np.random.lognormal(10, 0.5, 1000), [1e7, 2e7]])

df = pd.DataFrame({"income": values})

# TODO: Implement iqr_bounds and detect_outliers_iqr
# TODO: Implement detect_outliers_zscore
# TODO: Apply capping and log1p transformation

#First task
def iqr_bounds(s,k=1.5):
    q1,q3 =s.quantile(0.25),s.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr,q3 + k * iqr
lower, upper = iqr_bounds(df["income"],k=1.5)
mask_iqr = (df["income"] < lower) | (df["income"] > upper)


#Second Task
income = df["income"].astype(float)
mean, std = income.mean(), income.std(ddof=0)

df["income_Z"]=(income-mean)/std
mask_Z = df["income_Z"].abs() > 3
print("Z-score outliers:\n",df[mask_Z])

#Third Task
lower,upper = iqr_bounds(df["income"],k=1.5)
df_no_outliers = df[~((df["income"] < lower) | (df["income"] > upper))]
df_capped = df.copy()
df_capped["income_capped"] =df_capped["income"].clip(lower=lower,upper=upper)
df_trans=df.copy()
df_trans["income_log1p"]=np.log1p(df_trans["income"])
raw = df['income'].copy()

print("Outliers IQR:", mask_iqr.sum())
print("Outliers z-score:", mask_Z.sum())
print("Raw mean:", raw.mean())
print("Capped mean:", df_capped.mean())
print("Log1p mean:", df_trans.mean())