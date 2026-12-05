import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
tr=pd.read_csv('data/raw/train.csv'); y=(tr.attrition=='Yes').astype(int).values
X=tr.drop(columns=['id','attrition']).copy()
cats=[c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) or X[c].dtype==bool]
X=pd.get_dummies(X,columns=cats,dtype=float); X=(X-X.mean())/X.std()
oof=np.zeros(len(tr))
for a,b in StratifiedKFold(5,shuffle=True,random_state=0).split(X,y):
    m=LogisticRegression(C=1.0,max_iter=500).fit(X.iloc[a],y[a]); oof[b]=m.predict_proba(X.iloc[b])[:,1]
print('LogReg OOF AUC',round(roc_auc_score(y,oof),5))
c=pd.Series(m.coef_[0],index=X.columns); print(c.reindex(c.abs().sort_values(ascending=False).index).head(10).round(3).to_string())
