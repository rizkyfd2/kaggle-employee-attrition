import numpy as np, pandas as pd, time
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
tr=pd.read_csv('data/raw/train.csv'); y=(tr.attrition=='Yes').astype(int).values
X=tr.drop(columns=['id','attrition']).copy()
cats=[c for c in X.columns if X[c].dtype==object or str(X[c].dtype) in('str','string','bool')]
for c in cats: X[c]=X[c].astype('category')
print('cats',cats,flush=True)
skf=StratifiedKFold(5,shuffle=True,random_state=0)
oof=np.zeros(len(tr)); t=time.time()
for f,(a,b) in enumerate(skf.split(X,y)):
    m=lgb.LGBMClassifier(n_estimators=2000,learning_rate=0.05,num_leaves=31,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1,n_jobs=-1)
    m.fit(X.iloc[a],y[a],eval_set=[(X.iloc[b],y[b])],eval_metric='auc',callbacks=[lgb.early_stopping(100,verbose=False)])
    oof[b]=m.predict_proba(X.iloc[b])[:,1]
    print(f'fold{f} auc {roc_auc_score(y[b],oof[b]):.5f} iters {m.best_iteration_} {time.time()-t:.0f}s',flush=True)
print('LGBM OOF AUC',round(roc_auc_score(y,oof),5))
imp=pd.Series(m.feature_importances_,index=X.columns).sort_values(ascending=False); print(imp.head(10).to_string())
