"""Local inference service; trains once from the operator-selected SECOM folder."""
from pathlib import Path
import os
from hashlib import sha256
from functools import lru_cache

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
    training_scores = reducer.transform(cleaned)
    cls = LogisticRegression(class_weight='balanced',max_iter=1000,random_state=42).fit(training_scores,y.loc[train])
    pos = list(cls.classes_).index(1)
    artifacts = (prep.imputer.statistics_, prep.scaler.mean_, prep.scaler.scale_,
                 reducer.mean_, reducer.components_, cls.coef_, cls.intercept_)
    digest = sha256(repr((prep.raw_columns, prep.retained_after_constant)).encode())
    for artifact in artifacts:
        digest.update(np.asarray(artifact, dtype='<f8').tobytes())
    model_id = f'pca{reducer.n_components_}-logistic-{digest.hexdigest()[:16]}'
    app = FastAPI(title='Manufacturing Failure Inference')

    @lru_cache(maxsize=1)
    def get_explainer():
        try:
            import shap
        except ImportError as exc:
            raise HTTPException(503, detail='Install requirements-explain.txt to enable explanations.') from exc
        background = shap.maskers.Independent(training_scores, max_samples=len(training_scores))
        return shap.LinearExplainer(cls, background)

    @app.get('/health')
    def health() -> dict:
        return {'status':'ready','expected_sensor_count':len(X.columns)}

    def transform(payload: Payload) -> np.ndarray:
        if len(payload.sensors) != len(X.columns):
            raise HTTPException(422, detail=f'Expected {len(X.columns)} sensors in original SECOM column order.')
        raw = np.asarray(payload.sensors,dtype=np.float64)
        if not np.isfinite(raw).any():
            raise HTTPException(422,detail='At least one sensor value is required.')
        # Reject extrapolation so extreme that squared entries can overflow.
        if np.nanmax(np.abs(raw)) > 1e12:
            raise HTTPException(422,detail='Sensor magnitude exceeds supported bound.')
        row = pd.DataFrame([raw],columns=X.columns)
        return reducer.transform(prep.transform(row))

    @app.post('/predict')
    def predict(payload: Payload) -> dict:
        transformed = transform(payload)
        return {'label':int(cls.predict(transformed)[0]),
                'failure_probability_score':float(cls.predict_proba(transformed)[0,pos])}

    @app.post('/explain')
    def explain(payload: Payload) -> dict:
        transformed = transform(payload)
        explanation = get_explainer()(transformed)
        logit = float(cls.decision_function(transformed)[0])
        baseline = float(explanation.base_values[0])
        contributions = explanation.values[0]
        return {
            'model_id': model_id,
            'output_scale': 'logit',
            'positive_label': int(cls.classes_[1]),
            'logit': logit,
            'baseline': baseline,
            'contributions': {f'PC{i}': float(value) for i, value in enumerate(contributions, 1)},
        }
    return app
