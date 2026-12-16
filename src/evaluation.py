from __future__ import annotations
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

def compare_classifiers(Z_train, y_train, Z_test, y_test, k: int, pca: PCA | None = None) -> dict:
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
        results[name] = {"balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
            "macro_f1": float(f1_score(y_test, pred, average="macro")),
            "failure_precision": float(precision_score(y_test, pred, pos_label=1, zero_division=0)),
            "failure_recall": float(recall_score(y_test, pred, pos_label=1, zero_division=0)),
            "pr_auc": float(average_precision_score((np.asarray(y_test)==1).astype(int), prob)),
            "confusion_matrix": confusion_matrix(y_test, pred, labels=[-1,1]).tolist()}
    return results
