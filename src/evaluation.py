from __future__ import annotations
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

def compare_classifiers(Z_train, y_train, Z_test, y_test, k: int, pca: PCA | None = None,
                        *, predictions: dict | None = None) -> dict:
    if pca is None:
        pca = PCA(n_components=k, svd_solver="full").fit(Z_train)
    transformed_train = pca.transform(Z_train)[:, :k]
    transformed_test = pca.transform(Z_test)[:, :k]
    results = {}
    for name, train_x, test_x in [("full_standardized", Z_train, Z_test), ("pca_scores", transformed_train, transformed_test)]:
        model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=42)
        model.fit(train_x, y_train)
        pred = model.predict(test_x)
        prob = model.predict_proba(test_x)[:, list(model.classes_).index(1)]
        if predictions is not None:
            predictions[name] = (pred, prob)
        results[name] = {"balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
            "macro_f1": float(f1_score(y_test, pred, average="macro")),
            "failure_precision": float(precision_score(y_test, pred, pos_label=1, zero_division=0)),
            "failure_recall": float(recall_score(y_test, pred, pos_label=1, zero_division=0)),
            "pr_auc": float(average_precision_score((np.asarray(y_test)==1).astype(int), prob)),
            "confusion_matrix": confusion_matrix(y_test, pred, labels=[-1,1]).tolist()}
    return results


def paired_bootstrap(y, baseline, reduced, *, seed=42, repeats=1000):
    """Estimate paired test-set differences with each class size fixed."""
    labels = np.asarray(y)
    strata = [np.flatnonzero(labels == label) for label in (-1, 1)]
    if any(not len(indices) for indices in strata) or sum(map(len, strata)) != len(labels):
        raise ValueError("Both SECOM labels are required for the paired bootstrap")
    if repeats < 1:
        raise ValueError("At least one replicate is required")
    rng = np.random.default_rng(seed)
    observed = np.empty((repeats, 2))
    for draw in range(repeats):
        indices = np.concatenate([rng.choice(rows, len(rows), replace=True) for rows in strata])
        gold = labels[indices]
        observed[draw, 0] = (average_precision_score(gold == 1, reduced[1][indices])
                             - average_precision_score(gold == 1, baseline[1][indices]))
        observed[draw, 1] = (balanced_accuracy_score(gold, reduced[0][indices])
                             - balanced_accuracy_score(gold, baseline[0][indices]))
    intervals = np.quantile(observed, [.025, .975], axis=0).T.tolist()
    return dict(seed=seed, valid_replicates=repeats, confidence=.95,
                pca_minus_full_average_precision=intervals[0],
                pca_minus_full_balanced_accuracy=intervals[1])
