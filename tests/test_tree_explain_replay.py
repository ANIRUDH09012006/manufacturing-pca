import pytest

from src.io import make_fixture


def test_selected_forest_explanation_is_probability_additive(tmp_path):
    pytest.importorskip('shap')
    from src.tree_explain_replay import run

    make_fixture(tmp_path)
    report = run(tmp_path, components=10, top_k=3)
    assert report['class_order'] == [-1, 1]
    assert report['output_scale'] == 'class probability'
    assert len(report['selected_features']) == 10
    assert len(report['top_contributions']) == 3
    assert report['baseline'] + sum(x['contribution'] for x in report['top_contributions']) + report['residual_contribution'] == pytest.approx(report['probability'], abs=1e-5)
    assert report['additivity_error'] < 1e-5
