"""Local inference service; trains once from the operator-selected SECOM folder."""
from pathlib import Path
import os

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, FiniteFloat
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from .io import load_secom, split_indices
from .preprocess import SensorPreprocessor

class Payload(BaseModel):
    sensors: list[FiniteFloat | None]

def create_app(data: Path | None = None) -> FastAPI:
    data = data or Path(os.environ.get('SECOM_DATA', 'data/raw'))
    X, y, _ = load_secom(data/'secom.data',data/'secom_labels.data')
    train = split_indices(X,y,42).split.eq('train')
    prep = SensorPreprocessor().fit(X.loc[train])
    cleaned = prep.transform(X.loc[train])
    reducer = PCA(n_components=min(40,*cleaned.shape),svd_solver='full').fit(cleaned)
    cls = LogisticRegression(class_weight='balanced',max_iter=1000,random_state=42).fit(reducer.transform(cleaned),y.loc[train])
    pos = list(cls.classes_).index(1)
    app = FastAPI(title='Manufacturing Failure Inference')

    @app.get('/health')
    def health() -> dict:
        return {'status':'ready','expected_sensor_count':len(X.columns)}

    @app.post('/predict')
    def predict(payload: Payload) -> dict:
        if len(payload.sensors) != len(X.columns):
            raise HTTPException(422, detail=f'Expected {len(X.columns)} sensors in original SECOM column order.')
        raw = np.asarray(payload.sensors,dtype=np.float64)
        if not np.isfinite(raw).any():
            raise HTTPException(422,detail='At least one sensor value is required.')
        # Reject extrapolation so extreme that squared entries can overflow.
        if np.nanmax(np.abs(raw)) > 1e12:
            raise HTTPException(422,detail='Sensor magnitude exceeds supported bound.')
        row = pd.DataFrame([raw],columns=X.columns)
        transformed = reducer.transform(prep.transform(row))
        return {'label':int(cls.predict(transformed)[0]),
                'failure_probability_score':float(cls.predict_proba(transformed)[0,pos])}
    return app
