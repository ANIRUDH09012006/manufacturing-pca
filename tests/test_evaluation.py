import numpy as np
from src.evaluation import compare_classifiers

def test_classifier_comparison_has_both_views():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 4)); y = np.where(X[:, 0] > 0, 1, -1)
    result = compare_classifiers(X[:60], y[:60], X[60:], y[60:], 2)
    assert set(result) == {"full_standardized", "pca_scores"}
    assert 0 <= result["full_standardized"]["balanced_accuracy"] <= 1

def test_pca_classifier_uses_scores_not_first_raw_columns():
    rng = np.random.default_rng(13)
    labels = np.tile([-1, 1], 90)
    X = np.column_stack([rng.normal(0, .01, len(labels)), 30 * labels])
    scores = compare_classifiers(X[:130], labels[:130], X[130:], labels[130:], 1)
    assert scores['pca_scores']['balanced_accuracy'] == 1.0


def test_paired_bootstrap_is_reproducible_and_identical_models_have_zero_difference():
    import numpy as np
    import pytest
    from src.evaluation import paired_bootstrap

    labels = np.array([-1, -1, 1, 1])
    model = (labels, np.array([.1, .3, .6, .8]))
    result = paired_bootstrap(labels, model, model, seed=21, repeats=10)
    assert result == paired_bootstrap(labels, model, model, seed=21, repeats=10)
    assert result['pca_minus_full_average_precision'] == [0, 0]
    assert result['pca_minus_full_balanced_accuracy'] == [0, 0]
    with pytest.raises(ValueError):
        paired_bootstrap(np.ones(4), model, model)
