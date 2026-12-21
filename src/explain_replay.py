"""Verify one held-out prediction and log its PCA explanation locally."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
import platform
import pandas as pd

from fastapi.testclient import TestClient
import mlflow

from .api import create_app
from .io import load_secom, split_indices


def run(data: Path, tracking: Path) -> str:
    readings, labels = data / 'secom.data', data / 'secom_labels.data'
    X, y, _ = load_secom(readings, labels)
    split = split_indices(X, y, 42).split
    example = X.loc[split.eq('test')].iloc[0]
    payload = {'sensors': [float(value) if math.isfinite(value) else None for value in example]}

    app = create_app(data)
    with TestClient(app) as client:
        prediction = client.post('/predict', json=payload)
        prediction.raise_for_status()
        response = client.post('/explain', json=payload)
        response.raise_for_status()
        manifest = client.get('/model').json()
    evidence = response.json()
    score = prediction.json()['failure_probability_score']
    prep, reducer, classifier = app.state.fitted
    direct = classifier.predict_proba(reducer.transform(prep.transform(
        pd.DataFrame([example.to_numpy()], columns=X.columns))))[0, list(classifier.classes_).index(1)]
    direct_error = abs(float(direct) - score)
    if (direct_error > 1e-6 or prediction.json()['model_id'] != manifest['model_id']
            or manifest['model_id'] != evidence['model_id']):
        raise RuntimeError('Direct, HTTP or model manifest prediction identity differs')
    reconstructed = evidence['baseline'] + math.fsum(evidence['contributions'].values())
    logit = evidence['logit']
    error = abs(reconstructed - logit)
    if error > 1e-5:
        raise RuntimeError('SHAP contributions do not reconstruct the served logit')
    sensor_error = abs(evidence['sensor_baseline'] + math.fsum(evidence['sensor_contributions'].values()) - logit)
    if sensor_error > 1e-5:
        raise RuntimeError('Sensor contributions do not reconstruct the served logit')
    expected_score = math.exp(min(0, logit)) / (1 + math.exp(-abs(logit)))
    if not math.isclose(expected_score, score, abs_tol=1e-9):
        raise RuntimeError('SHAP logit does not correspond to the API prediction')

    mlflow.set_tracking_uri(tracking.resolve().as_uri())
    mlflow.set_experiment('manufacturing-pca-explain')
    with mlflow.start_run() as replay:
        run_id = replay.info.run_id
        expected = {
            'model_id': evidence['model_id'],
            'readings_sha256': sha256(readings.read_bytes()).hexdigest(),
            'labels_sha256': sha256(labels.read_bytes()).hexdigest(),
            'split_sha256': sha256(','.join(split).encode()).hexdigest(),
            'split_seed': '42',
            'python': platform.python_version(),
            'components': str(len(evidence['contributions'])),
            'positive_label': str(manifest['positive_label']),
            'sklearn_version': manifest['sklearn_version'],
        }
        mlflow.log_params(expected)
        mlflow.log_metrics({'shap_additivity_error': error, 'sensor_additivity_error': sensor_error,
                            'direct_http_parity_error': direct_error, 'failure_probability_score': score})
        mlflow.log_dict(evidence, 'explanation.json')
        mlflow.log_dict(manifest, 'model_manifest.json')
    logged = mlflow.get_run(run_id).data
    if logged.params != expected or logged.metrics['shap_additivity_error'] != error:
        raise RuntimeError('MLflow run did not preserve the replay evidence')
    return run_id


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--tracking', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.data, args.tracking))
