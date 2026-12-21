import pytest
pytest.importorskip('fastapi')
from fastapi.testclient import TestClient

from src.api import create_app
from src.io import load_secom, make_fixture

def test_fixture_inference_and_bad_request(tmp_path):
    make_fixture(tmp_path)
    X, _, _ = load_secom(tmp_path/'secom.data',tmp_path/'secom_labels.data')
    row = [None if item != item else float(item) for item in X.iloc[0]]
    api = TestClient(create_app(tmp_path))
    assert api.get('/health').json()['expected_sensor_count'] == len(row)
    assert api.post('/predict',json={'sensors':row[:2]}).status_code == 422
    assert api.post('/predict',json={'sensors':[None]*len(row)}).status_code == 422
    out = api.post('/predict',json={'sensors':row})
    assert out.status_code == 200
    assert out.json()['label'] in (-1,1)
    assert 0 <= out.json()['failure_probability_score'] <= 1


def test_explanation_reconstructs_served_logit(tmp_path):
    import math

    pytest.importorskip('shap')
    make_fixture(tmp_path)
    X, _, _ = load_secom(tmp_path/'secom.data', tmp_path/'secom_labels.data')
    row = [None if item != item else float(item) for item in X.iloc[0]]
    with TestClient(create_app(tmp_path)) as api:
        assert api.post('/explain', json={'sensors': row[:2]}).status_code == 422
        explained = api.post('/explain', json={'sensors': row})
        explained.raise_for_status()
        result = explained.json()
        probability = api.post('/predict', json={'sensors': row}).json()['failure_probability_score']
    assert result['positive_label'] == 1
    assert result['output_scale'] == 'logit'
    assert result['baseline'] + math.fsum(result['contributions'].values()) == pytest.approx(result['logit'])
    assert result['sensor_baseline'] + math.fsum(result['sensor_contributions'].values()) == pytest.approx(result['logit'], abs=1e-5)
    assert result['sensor_attribution_space'] == 'training-imputed standardized sensors'
    assert set(result['sensor_contributions']).issubset(set(X.columns))
    assert probability == pytest.approx(1 / (1 + math.exp(-result['logit'])))
