from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, average_precision_score, precision_recall_curve
ROOT=Path(__file__).resolve().parents[1]

def metrics_at(y,p,t):
    tn,fp,fn,tp=map(int,confusion_matrix(y,np.asarray(p)>=t,labels=[0,1]).ravel())
    return dict(TN=tn,FP=fp,FN=fn,TP=tp,Precision=tp/max(1,tp+fp),Recall=tp/max(1,tp+fn),F1=2*tp/max(1,2*tp+fp+fn),FPR=fp/max(1,fp+tn))

def financial(frame,t,cost,recovery):
    flag=frame.score>=t; fraud=frame.Class==1
    detected=float(frame.loc[flag&fraud,'Amount'].sum()); missed=float(frame.loc[~flag&fraud,'Amount'].sum()); review=float(flag.sum()*cost)
    return dict(detected=detected,missed=missed,review=review,benefit=detected*recovery-review)

def connection():
    path=ROOT/'database/history.db'; path.parent.mkdir(exist_ok=True)
    db=sqlite3.connect(path)
    db.execute('CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, timestamp TEXT DEFAULT CURRENT_TIMESTAMP, source TEXT, model TEXT, amount REAL, risk REAL, threshold REAL, flagged INTEGER, review TEXT DEFAULT "Pending")')
    return db

def log(frame,name,threshold,source):
    with connection() as db:
        db.executemany('INSERT INTO history(source,model,amount,risk,threshold,flagged) VALUES (?,?,?,?,?,?)',[(source,name,float(r.Amount),float(r.risk_score),float(threshold),int(r.flagged)) for r in frame.itertuples()])

def history():
    with connection() as db: return pd.read_sql_query('SELECT * FROM history ORDER BY id DESC',db)

def review(id,status):
    with connection() as db: db.execute('UPDATE history SET review=? WHERE id=?',(status,int(id)))

def explain(bundle,frame):
    import shap
    model=bundle['model']; X=frame[bundle['features']]
    if hasattr(model,'steps'):
        scaler,est=model.steps[0][1],model.steps[-1][1]
        # Zero in standardized space is the training mean.
        explainer=shap.LinearExplainer(est,np.zeros((1,X.shape[1])))
        vals=explainer(scaler.transform(X)).values
    else:
        vals=shap.TreeExplainer(model)(X).values
    vals=np.asarray(vals)
    if vals.ndim==3: vals=vals[:,:,1]
    return pd.DataFrame({'Feature':bundle['features'],'Contribution':vals[0]}).sort_values('Contribution',key=abs,ascending=False)
