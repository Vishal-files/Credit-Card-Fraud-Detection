import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from .train import ROOT, FEATURES
from .advanced import metrics_at

def run():
    df=pd.read_csv(ROOT/'data/creditcard.csv')[FEATURES+['Class']].drop_duplicates()
    tr,te=train_test_split(df,test_size=.2,stratify=df.Class,random_state=42)
    tr,va=train_test_split(tr,test_size=.25,stratify=tr.Class,random_state=42)
    scaler=StandardScaler().fit(tr[FEATURES]); X=scaler.transform(tr[FEATURES]); y=tr.Class
    rows=[]
    for name,sampler,weight in [('Baseline',None,None),('Class weighting',None,'balanced'),('Undersampling',RandomUnderSampler(random_state=42),None),('Oversampling',RandomOverSampler(random_state=42),None),('SMOTE',SMOTE(random_state=42),None)]:
        print(name,flush=True); a,b=sampler.fit_resample(X,y) if sampler else (X,y)
        model=LogisticRegression(max_iter=1000,class_weight=weight).fit(a,b)
        p=model.predict_proba(scaler.transform(va[FEATURES]))[:,1]; pr,re,t=precision_recall_curve(va.Class,p); cutoff=t[np.argmax(2*pr[:-1]*re[:-1]/np.maximum(pr[:-1]+re[:-1],1e-12))]
        q=model.predict_proba(scaler.transform(te[FEATURES]))[:,1]
        rows.append(dict(Technique=name,Training_rows=len(b),Threshold=cutoff,Validation_AP=average_precision_score(va.Class,p),Test_AP=average_precision_score(te.Class,q),**metrics_at(te.Class,q,cutoff)))
    pd.DataFrame(rows).to_csv(ROOT/'reports/imbalance.csv',index=False)
if __name__=='__main__': run()
