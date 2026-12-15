import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from .train import ROOT, FEATURES

def run():
    df=pd.read_csv(ROOT/'data/creditcard.csv')[FEATURES+['Class']].drop_duplicates()
    tr,te=train_test_split(df,test_size=.2,stratify=df.Class,random_state=42)
    tr,va=train_test_split(tr,test_size=.25,stratify=tr.Class,random_state=42)
    report=json.loads((ROOT/'reports/metrics.json').read_text())
    for item in report['metrics']:
        name=item['model'].replace(' ','_'); model=joblib.load(ROOT/'models'/f'{name}.joblib')['model']
        va[['Class','Amount']].assign(score=model.predict_proba(va[FEATURES])[:,1]).to_csv(ROOT/'reports'/f'validation_{name}.csv',index=False)
    te.sample(min(1000,len(te)),random_state=42).to_csv(ROOT/'data/simulation_transactions.csv',index=False)
if __name__=='__main__': run()
