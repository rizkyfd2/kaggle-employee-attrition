import numpy as np, pandas as pd, time, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier
tr=pd.read_csv('data/raw/train.csv'); te=pd.read_csv('data/raw/test.csv'); y=(tr.attrition=='Yes').astype(int).values
def fe(d):
    d=d.drop(columns=['id','attrition'],errors='ignore').copy()
    d['burn_minus_eng']=d.burnout_score-d.engagement_score
    d['burn_x_over']=d.burnout_score*d.overtime_hours_per_week
    d['support_minus_burn']=d.manager_support_score-d.burnout_score
    d['income_per_year']=d.monthly_income/(d.total_working_years+1)
    d['tenure_ratio']=d.years_at_company/(d.total_working_years+0.1)
    d['promo_gap']=d.years_since_promotion/(d.years_at_company+0.1)
    d['stress']=d.burnout_score+d.overtime_hours_per_week/3-d.work_life_balance_score
    return d
A,B=fe(tr),fe(te); cats=[c for c in A.columns if not pd.api.types.is_numeric_dtype(A[c]) or A[c].dtype==bool]
for c in cats:
    A[c]=A[c].astype(str); B[c]=B[c].astype(str)
Ac,Bc=A.copy(),B.copy()                       # catboost: string cats
Ax,Bx=A.copy(),B.copy()                       # xgboost: category dtype
for c in cats:
    u=sorted(set(A[c])|set(B[c])); Ax[c]=pd.Categorical(A[c],categories=u); Bx[c]=pd.Categorical(B[c],categories=u)
Al,Bl=Ax.copy(),Bx.copy()                     # lightgbm: same
skf=list(StratifiedKFold(5,shuffle=True,random_state=0).split(A,y))
O={k:np.zeros(len(y)) for k in ('lgb','xgb','cat')}; T={k:np.zeros(len(te)) for k in O}; t0=time.time()
for f,(a,b) in enumerate(skf):
    m=lgb.LGBMClassifier(n_estimators=4000,learning_rate=0.02,num_leaves=15,min_child_samples=100,subsample=0.7,subsample_freq=1,colsample_bytree=0.6,reg_lambda=5,verbose=-1,n_jobs=-1)
    m.fit(Al.iloc[a],y[a],eval_set=[(Al.iloc[b],y[b])],eval_metric='auc',callbacks=[lgb.early_stopping(200,verbose=False)])
    O['lgb'][b]=m.predict_proba(Al.iloc[b])[:,1]; T['lgb']+=m.predict_proba(Bl)[:,1]/5
    x=xgb.XGBClassifier(n_estimators=4000,learning_rate=0.03,max_depth=5,min_child_weight=20,subsample=0.7,colsample_bytree=0.6,reg_lambda=5,tree_method='hist',device='cuda',enable_categorical=True,eval_metric='auc',early_stopping_rounds=200,verbosity=0)
    x.fit(Ax.iloc[a],y[a],eval_set=[(Ax.iloc[b],y[b])],verbose=False)
    O['xgb'][b]=x.predict_proba(Ax.iloc[b])[:,1]; T['xgb']+=x.predict_proba(Bx)[:,1]/5
    c=CatBoostClassifier(iterations=3000,learning_rate=0.05,depth=6,eval_metric='AUC',od_type='Iter',od_wait=200,cat_features=cats,verbose=0,task_type='GPU')
    c.fit(Ac.iloc[a],y[a],eval_set=(Ac.iloc[b],y[b]))
    O['cat'][b]=c.predict_proba(Ac.iloc[b])[:,1]; T['cat']+=c.predict_proba(Bc)[:,1]/5
    print(f'fold{f} '+' '.join(f'{k} {roc_auc_score(y[b],O[k][b]):.5f}' for k in O)+f' {time.time()-t0:.0f}s',flush=True)
for k in O: print(k,'OOF',round(roc_auc_score(y,O[k]),5))
r=lambda v: rankdata(v)/len(v)
print('avg3',round(roc_auc_score(y,sum(r(O[k]) for k in O)),5))
print('lgb+cat',round(roc_auc_score(y,r(O['lgb'])+r(O['cat'])),5),'xgb+cat',round(roc_auc_score(y,r(O['xgb'])+r(O['cat'])),5))
np.save('oof3.npy',np.stack([O[k] for k in O])); np.save('test3.npy',np.stack([T[k] for k in T]))
