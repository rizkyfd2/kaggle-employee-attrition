"""Rank-average the three models' test predictions (written by 04_three_model_ensemble.py)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata
te = pd.read_csv('data/raw/test.csv'); ss = pd.read_csv('data/raw/sample_submission.csv')
T = np.load('test3.npy')
p = sum(rankdata(t) / len(t) for t in T) / 3
sub = pd.DataFrame({'id': te.id, 'attrition': p})
assert list(sub.columns) == list(ss.columns) and (sub.id.values == ss.id.values).all() and sub.attrition.notna().all()
sub.to_csv('submission.csv', index=False)
