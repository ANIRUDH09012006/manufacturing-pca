"""Rebuild and explain the tree-importance forest from the advanced benchmark."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from .io import load_secom, split_indices
from .preprocess import SensorPreprocessor


def forest():
    return RandomForestClassifier(n_estimators=100, class_weight='balanced',
                                  n_jobs=1, random_state=42)


def run(data: Path, components=40, top_k=10):
    import shap

    readings, labels = data/'secom.data', data/'secom_labels.data'
    X, y, _ = load_secom(readings, labels)
    split = split_indices(X, y, 42).split
    train, test = split.eq('train'), split.eq('test')
    prep = SensorPreprocessor().fit(X.loc[train])
    fitted = prep.transform(X.loc[train])
    heldout = prep.transform(X.loc[test])
    k = min(components, fitted.shape[1], len(fitted)-1)
    if k < 1 or not 1 <= top_k <= k:
        raise ValueError('Invalid component or top-k count')
    selected = np.argsort(-forest().fit(fitted, y.loc[train]).feature_importances_,
                          kind='stable')[:k]
    model = forest().fit(fitted[:,selected], y.loc[train])
    row = heldout[:1,selected]
    pos = list(model.classes_).index(1)
    probability = float(model.predict_proba(row)[0,pos])
    heldout_ap = float(average_precision_score(y.loc[test].to_numpy() == 1,
                                               model.predict_proba(heldout[:,selected])[:,pos]))
    explainer = shap.TreeExplainer(model, model_output='raw')
    raw = explainer.shap_values(row)
    values = np.asarray(raw[pos][0] if isinstance(raw, list) else raw[0,:,pos], dtype=float)
    baseline = float(np.asarray(explainer.expected_value)[pos])
    if not np.isclose(baseline + np.sum(values), probability, atol=1e-5):
        raise RuntimeError('Forest explanation did not reconstruct class-1 probability')
    order = np.argsort(-np.abs(values), kind='stable')
    shown = order[:top_k]
    remaining = float(np.sum(values[order[top_k:]]))
    names = [prep.retained_after_constant[index] for index in selected]
    identity = sha256(selected.tobytes()+readings.read_bytes()+labels.read_bytes()
                      + ','.join(split).encode() + sklearn.__version__.encode()).hexdigest()[:16]
    return {
        'model_id':f'tree-importance-{k}-forest-seed42-{identity}',
        'model_identity':'advanced benchmark tree_importance/random_forest; separate from served logistic model',
        'input_space':'training-imputed standardized selected sensors',
        'output_scale':'class probability', 'class_order':[int(label) for label in model.classes_],
        'positive_label':1, 'baseline':baseline, 'probability':probability,
        'selected_features':names, 'top_contributions':[
            {'sensor':names[index], 'contribution':float(values[index])} for index in shown],
        'residual_contribution':remaining,
        'additivity_error':abs(baseline + float(np.sum(values)) - probability),
        'heldout_average_precision':heldout_ap,
        'train_rows':int(train.sum()), 'heldout_rows':int(test.sum()),
        'sklearn_version':sklearn.__version__,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=10)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(args.data, top_k=args.top_k), indent=2)+'\n')
