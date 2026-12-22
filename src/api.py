"""Local inference service; trains once from the operator-selected SECOM folder."""
from pathlib import Path
import os
from hashlib import sha256
from functools import lru_cache

import pandas as pd
import numpy as np
import sklearn
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, FiniteFloat
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from .io import load_secom, split_indices
from .preprocess import SensorPreprocessor

class Payload(BaseModel):
    sensors: list[FiniteFloat | None]

def create_app(data: Path | None = None) -> FastAPI:
    data = data or Path(os.environ.get('SECOM_DATA', 'data/raw'))
    readings, labels = data/'secom.data', data/'secom_labels.data'
    X, y, _ = load_secom(readings,labels)
    split = split_indices(X,y,42).split
    train = split.eq('train')
    prep = SensorPreprocessor().fit(X.loc[train])
    cleaned = prep.transform(X.loc[train])
    reducer = PCA(n_components=min(40,*cleaned.shape),svd_solver='full').fit(cleaned)
    training_scores = reducer.transform(cleaned)
    # The linear map is exact after training-fitted imputation and scaling.
    cleaned_background = np.mean(cleaned, axis=0)
    cls = LogisticRegression(class_weight='balanced',max_iter=1000,random_state=42).fit(training_scores,y.loc[train])
    pos = list(cls.classes_).index(1)
    artifacts = (prep.imputer.statistics_, prep.scaler.mean_, prep.scaler.scale_,
                 reducer.mean_, reducer.components_, cls.coef_, cls.intercept_)
    manifest = {
        'schema_version': 1,
        'pipeline_role': 'local_serving',
        'reducer': 'PCA',
        'components': int(reducer.n_components_),
        'estimator': 'balanced_logistic_regression',
        'positive_label': 1,
        'seed': 42,
        'train_rows': int(train.sum()),
        'raw_feature_names': prep.raw_columns,
        'retained_feature_names': prep.retained_after_constant,
        'readings_sha256': sha256(readings.read_bytes()).hexdigest(),
        'labels_sha256': sha256(labels.read_bytes()).hexdigest(),
        'split_sha256': sha256(','.join(split).encode()).hexdigest(),
        'sklearn_version': sklearn.__version__,
    }
    digest = sha256(repr(manifest).encode())
    for artifact in artifacts:
        digest.update(np.asarray(artifact, dtype='<f8').tobytes())
    model_id = f'pca{reducer.n_components_}-logistic-{digest.hexdigest()[:16]}'
    manifest['model_id'] = model_id
    app = FastAPI(title='Manufacturing Failure Inference')
    # Retain the fitted objects for direct parity checks and process-local use.
    app.state.fitted = (prep, reducer, cls)
    app.state.model_manifest = manifest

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
        return {'status':'ready','expected_sensor_count':len(X.columns),'model_id':model_id}

    @app.get('/model')
    def model() -> dict:
        return manifest

    def clean(payload: Payload) -> np.ndarray:
        if len(payload.sensors) != len(X.columns):
            raise HTTPException(422, detail=f'Expected {len(X.columns)} sensors in original SECOM column order.')
        raw = np.asarray(payload.sensors,dtype=np.float64)
        if not np.isfinite(raw).any():
            raise HTTPException(422,detail='At least one sensor value is required.')
        # Reject extrapolation so extreme that squared entries can overflow.
        if np.nanmax(np.abs(raw)) > 1e12:
            raise HTTPException(422,detail='Sensor magnitude exceeds supported bound.')
        row = pd.DataFrame([raw],columns=X.columns)
        return prep.transform(row)

    def transform(payload: Payload) -> np.ndarray:
        return reducer.transform(clean(payload))

    @app.post('/predict')
    def predict(payload: Payload) -> dict:
        transformed = transform(payload)
        return {'model_id':model_id, 'label':int(cls.predict(transformed)[0]),
                'failure_probability_score':float(cls.predict_proba(transformed)[0,pos])}

    @app.post('/explain')
    def explain(payload: Payload, top_k: int | None = Query(default=None, ge=1)) -> dict:
        cleaned_row = clean(payload)
        transformed = reducer.transform(cleaned_row)
        explanation = get_explainer()(transformed)
        logit = float(cls.decision_function(transformed)[0])
        baseline = float(explanation.base_values[0])
        contributions = explanation.values[0]
        if top_k is not None and top_k > len(contributions):
            raise HTTPException(422, detail='top_k exceeds the fitted component count')
        ordered = np.argsort(-np.abs(contributions), kind='stable')
        shown = ordered if top_k is None else ordered[:top_k]
        residual = float(np.sum(contributions[ordered[len(shown):]]))
        # PCA transform: scores = (standardized sensors - reducer.mean_) @ components_.T.
        # Linear logit: intercept + scores @ coef_.T. This folds both maps together.
        sensor_weights = cls.coef_[0] @ reducer.components_
        sensor_values = (cleaned_row[0] - cleaned_background) * sensor_weights
        sensor_baseline = float(cls.intercept_[0] + (cleaned_background - reducer.mean_) @ sensor_weights)
        if not np.isclose(sensor_baseline + np.sum(sensor_values), logit, atol=1e-5):
            raise RuntimeError('Sensor attribution failed logit reconstruction')
        return {
            'model_id': model_id,
            'output_scale': 'logit',
            'positive_label': int(cls.classes_[1]),
            'logit': logit,
            'baseline': baseline,
            'contributions': {f'PC{i+1}': float(contributions[i]) for i in shown},
            'residual_contribution': residual,
            'sensor_baseline': sensor_baseline,
            'sensor_attribution_space': 'training-imputed standardized sensors',
            'sensor_contributions': {str(name): float(value) for name, value in zip(prep.retained_after_constant, sensor_values)},
        }
    return app
