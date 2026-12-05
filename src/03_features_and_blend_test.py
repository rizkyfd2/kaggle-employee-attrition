import numpy as np, pandas as pd, time, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
import lightgbm as lgb
tr=pd.read_csv('data/raw/train.csv'); y=(tr.attrition=='Yes').astype(int).values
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
X0=fe(tr); cats=[c for c in X0.columns if not pd.api.types.is_numeric_dtype(X0[c]) or X0[c].dtype==bool]
Xg=X0.copy()
for c in cats: Xg[c]=Xg[c].astype('category')
Xl=pd.get_dummies(X0,columns=cats,dtype=float); Xl=(Xl-Xl.mean())/Xl.std()
skf=list(StratifiedKFold(5,shuffle=True,random_state=0).split(Xg,y))
og=np.zeros(len(y)); ol=np.zeros(len(y)); t=time.time()
for f,(a,b) in enumerate(skf):
    m=lgb.LGBMClassifier(n_estimators=4000,learning_rate=0.02,num_leaves=15,min_child_samples=100,subsample=0.7,subsample_freq=1,colsample_bytree=0.6,reg_lambda=5,verbose=-1,n_jobs=-1)
    m.fit(Xg.iloc[a],y[a],eval_set=[(Xg.iloc[b],y[b])],eval_metric='auc',callbacks=[lgb.early_stopping(200,verbose=False)])
    og[b]=m.predict_proba(Xg.iloc[b])[:,1]
    l=LogisticRegression(C=1.0,max_iter=500).fit(Xl.iloc[a],y[a]); ol[b]=l.predict_proba(Xl.iloc[b])[:,1]
    print(f'fold{f} lgb {roc_auc_score(y[b],og[b]):.5f} lr {roc_auc_score(y[b],ol[b]):.5f} it {m.best_iteration_} {time.time()-t:.0f}s',flush=True)
print('LGBM+FE OOF',round(roc_auc_score(y,og),5),'LR+FE OOF',round(roc_auc_score(y,ol),5))
r=lambda v: rankdata(v)/len(v)
for w in (0.5,0.7,0.85): print('blend lgb weight',w,round(roc_auc_score(y,w*r(og)+(1-w)*r(ol)),5))
np.save('oof_lgb.npy',og); np.save('oof_lr.npy',ol)
