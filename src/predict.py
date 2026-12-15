import numpy as np
import pandas as pd

def score(bundle, frame):
    features = bundle['features']
    missing = set(features)-set(frame.columns)
    if missing: raise ValueError('Missing columns: '+', '.join(sorted(missing)))
    X = frame[features].apply(pd.to_numeric,errors='raise')
    if X.empty or not np.isfinite(X.to_numpy()).all(): raise ValueError('Provide nonempty, finite numeric features.')
    p = bundle['model'].predict_proba(X)[:,1]
    out = frame.copy()
    out['risk_score'] = p*100
    out['flagged'] = p >= bundle['threshold']
    return out
