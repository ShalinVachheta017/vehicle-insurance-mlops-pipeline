"""5-fold benchmark of five alternatives and the current model, with call-budget, age and calibration tables.

python experiments/cv_benchmark.py notebook/data.csv   (about 6 minutes)
"""
import sys, time, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import MODEL_TRAINER_PARAMS
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
SEED=42
df=pd.read_csv(sys.argv[1]); y=df.Response.values
def base(d):
    X=pd.DataFrame({'Gender':(d.Gender=='Male').astype(int),'Age':d.Age,'Driving_License':d.Driving_License,
      'Region_Code':d.Region_Code,'Previously_Insured':d.Previously_Insured,'Annual_Premium':d.Annual_Premium,
      'Policy_Sales_Channel':d.Policy_Sales_Channel,'Vintage':d.Vintage,
      'VA_lt1':(d.Vehicle_Age=='< 1 Year').astype(int),'VA_gt2':(d.Vehicle_Age=='> 2 Years').astype(int),
      'Damage':(d.Vehicle_Damage=='Yes').astype(int)})
    return X
Xb=base(df)
def fe(X, fit_rows):
    # fit_rows: the training fold. Frequencies are counted there only.
    X=X.copy()
    X['Region_Code']=X.Region_Code.astype(int); X['Policy_Sales_Channel']=X.Policy_Sales_Channel.astype(int)
    X['region_freq']=X.Region_Code.map(X.Region_Code.iloc[fit_rows].value_counts(normalize=True)).fillna(0)
    X['channel_freq']=X.Policy_Sales_Channel.map(X.Policy_Sales_Channel.iloc[fit_rows].value_counts(normalize=True)).fillna(0)
    X['notins_damage']=((X.Previously_Insured==0)&(X.Damage==1)).astype(int)
    X['log_premium']=np.log1p(X.Annual_Premium)
    return X
Xf=fe(Xb, np.arange(len(Xb)))  # only for column positions below
cat_idx=[Xf.columns.get_loc('Region_Code'),Xf.columns.get_loc('Policy_Sales_Channel')]
models={
 'Logistic regression (baseline)':lambda: make_pipeline(ColumnTransformer([('oh',OneHotEncoder(handle_unknown='ignore',min_frequency=50),['Region_Code','Policy_Sales_Channel']),],remainder=StandardScaler()),LogisticRegression(max_iter=2000)),
 'Random forest (repo settings)':lambda: RandomForestClassifier(n_estimators=300,max_depth=10,min_samples_split=7,min_samples_leaf=6,criterion='entropy',n_jobs=2,random_state=101),
 'Gradient boosting':lambda: HistGradientBoostingClassifier(random_state=SEED),
 'Gradient boosting + class weights':lambda: HistGradientBoostingClassifier(class_weight='balanced',random_state=SEED),
 'Gradient boosting + features':lambda: HistGradientBoostingClassifier(categorical_features=cat_idx,max_iter=400,learning_rate=0.05,early_stopping=True,random_state=SEED),
 'Current model (tuned, 8 features)':lambda: HistGradientBoostingClassifier(random_state=SEED,**MODEL_TRAINER_PARAMS),
}
# The current model does not use these three columns.
Xc=Xb.drop(columns=['Gender','Driving_License','Vintage'])
skf=StratifiedKFold(5,shuffle=True,random_state=SEED)
out={}; oof_best=None
for name,mk in models.items():
    t=time.time(); aucs=[];aps=[];f1s=[];oof=np.zeros(len(y))
    for tr,te in skf.split(Xb,y):
        X=Xc if name.startswith('Current') else fe(Xb,tr) if 'features' in name and '+' in name else Xb
        Xtr,ytr=X.iloc[tr],y[tr]
        # threshold chosen on an inner validation split, never on the test fold
        a,b,ya,yb=train_test_split(Xtr,ytr,test_size=0.2,stratify=ytr,random_state=SEED)
        m=mk().fit(a,ya); pv=m.predict_proba(b)[:,1]
        ths=np.linspace(0.05,0.95,91); th=ths[np.argmax([f1_score(yb,pv>=t) for t in ths])]
        m=mk().fit(Xtr,ytr); p=m.predict_proba(X.iloc[te])[:,1]; oof[te]=p
        aucs.append(roc_auc_score(y[te],p)); aps.append(average_precision_score(y[te],p)); f1s.append(f1_score(y[te],p>=th))
    out[name]=dict(auc=(np.mean(aucs),np.std(aucs)),ap=(np.mean(aps),np.std(aps)),f1=(np.mean(f1s),np.std(f1s)),brier=brier_score_loss(y,oof),sec=time.time()-t)
    print(name,{k:(np.round(v,4) if not isinstance(v,float) else round(v,4)) for k,v in out[name].items()},flush=True)
    if name.startswith('Current'): oof_best=oof
# ranking, age and calibration tables: out-of-fold predictions of the current model
o=np.argsort(-oof_best); ys=y[o]; cum=np.cumsum(ys)/ys.sum(); n=len(y)
base_rate=y.mean()
rows=[]
for share in [0.05,0.10,0.20,0.28,0.30,0.40,0.50]:
    k=int(share*n); rows.append((share,cum[k-1],ys[:k].mean()/base_rate))
print('base rate',round(base_rate,4))
for r in rows: print('contact %.0f%%: recall %.3f lift %.2f'%(r[0]*100,r[1],r[2]))
k76=np.searchsorted(cum,0.76)+1; print('share needed for 76%% recall: %.3f'%(k76/n))
# fairness: recall by age band when contacting top 28%
k=int(0.28*n); sel=np.zeros(n,bool); sel[o[:k]]=True
bands=pd.cut(df.Age,[0,25,35,45,55,65,200],labels=['<=25','26-35','36-45','46-55','56-65','>65'])
g=pd.DataFrame({'band':bands,'y':y,'sel':sel})
print(g.groupby('band',observed=True).apply(lambda d: pd.Series({'customers':len(d),'interest_rate':d.y.mean(),'contacted_share':d.sel.mean(),'recall':d.sel[d.y==1].mean()})).round(3))
# calibration by decile
dec=pd.qcut(oof_best,10,labels=False,duplicates='drop')
print(pd.DataFrame({'p':oof_best,'y':y,'d':dec}).groupby('d').agg(pred=('p','mean'),obs=('y','mean')).round(3))
