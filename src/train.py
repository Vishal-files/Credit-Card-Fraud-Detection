from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_recall_curve, average_precision_score, roc_auc_score, confusion_matrix, precision_score, recall_score, f1_score)
from xgboost import XGBClassifier
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['Time'] + [f'V{i}' for i in range(1,29)] + ['Amount']

def train():
    df = pd.read_csv(ROOT/'data/creditcard.csv')
    df = df[FEATURES+['Class']].drop_duplicates()
    if df.isna().any().any() or not np.isfinite(df.to_numpy()).all() or set(df.Class.unique()) != {0,1}:
        raise ValueError('Expected finite numeric features and binary Class labels.')
    X, y = df[FEATURES], df.Class
    Xtr, Xt, ytr, yt = train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    Xtr, Xv, ytr, yv = train_test_split(Xtr,ytr,test_size=.25,stratify=ytr,random_state=42)
    candidates = {
        'Logistic Regression': make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=1000)),
        'Random Forest': RandomForestClassifier(n_estimators=100,max_depth=16,class_weight='balanced_subsample',n_jobs=-1,random_state=42),
        'XGBoost': XGBClassifier(n_estimators=200,max_depth=5,learning_rate=.1,scale_pos_weight=float((ytr==0).sum()/(ytr==1).sum()),eval_metric='logloss',random_state=42,n_jobs=4)}
    results, curves, matrices, validation = [], {}, {}, {}
    for name, model in candidates.items():
        print('Training',name,flush=True)
        model.fit(Xtr,ytr)
        pv = model.predict_proba(Xv)[:,1]
        p,r,t = precision_recall_curve(yv,pv)
        f = 2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12)
        threshold = float(t[np.argmax(f)])
        validation[name] = float(average_precision_score(yv,pv))
        prob = model.predict_proba(Xt)[:,1]
        pred = prob >= threshold
        results.append(dict(model=name,threshold=threshold,validation_ap=validation[name],average_precision=average_precision_score(yt,prob),roc_auc=roc_auc_score(yt,prob),precision=precision_score(yt,pred,zero_division=0),recall=recall_score(yt,pred,zero_division=0),f1=f1_score(yt,pred,zero_division=0)))
        p,r,_ = precision_recall_curve(yt,prob)
        curves[name] = dict(precision=p.tolist(),recall=r.tolist())
        matrices[name] = confusion_matrix(yt,pred,labels=[0,1]).tolist()
        joblib.dump(dict(model=model,threshold=threshold,features=FEATURES),ROOT/'models'/ (name.replace(' ','_')+'.joblib'))
    best = max(validation,key=validation.get)
    report = dict(best=best,metrics=results,curves=curves,matrices=matrices,counts={str(k):int(v) for k,v in y.value_counts().items()},test_fraud_rate=float(yt.mean()))
    (ROOT/'reports/metrics.json').write_text(json.dumps(report))
    pd.DataFrame(results).to_csv(ROOT/'reports/model_comparison.csv',index=False)
    fig,ax=plt.subplots()
    for name,c in curves.items(): ax.plot(c['recall'],c['precision'],label=name)
    ax.axhline(yt.mean(),linestyle='--',label='Random baseline'); ax.set(xlabel='Recall',ylabel='Precision'); ax.legend(); fig.tight_layout(); fig.savefig(ROOT/'reports/precision_recall.png'); plt.close(fig)
    fig,ax=plt.subplots(); sns.heatmap(matrices[best],annot=True,fmt='d',cmap='Blues',ax=ax,xticklabels=['Legitimate','Fraud'],yticklabels=['Legitimate','Fraud']); ax.set(xlabel='Predicted',ylabel='Actual',title=best); fig.tight_layout(); fig.savefig(ROOT/'reports/confusion_matrix.png'); plt.close(fig)
    Xt.assign(Class=yt).groupby('Class',group_keys=False).head(5).to_csv(ROOT/'data/demo_transactions.csv',index=False)
    print(pd.DataFrame(results).to_string(index=False)); print('Selected:',best)

if __name__=='__main__': train()
