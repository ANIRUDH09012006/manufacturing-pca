from pathlib import Path
import numpy as np
from src.io import make_fixture, load_secom, split_indices
from src.preprocess import SensorPreprocessor
from src.reduction import fit_pca, reconstruct

def test_fixture_pipeline(tmp_path: Path):
    make_fixture(tmp_path)
    X, y, _ = load_secom(tmp_path/'secom.data', tmp_path/'secom_labels.data')
    splits = split_indices(X, y)
    assert set(splits.split) == {'train','validation','test'}
    p = SensorPreprocessor().fit(X.loc[splits.split == 'train'])
    Z = p.transform(X)
    model, k = fit_pca(Z[splits.split == 'train'])
    recon = reconstruct(model, Z[splits.split == 'test'], k)
    assert np.isfinite(recon).all() and 1 <= k <= Z.shape[1]

def test_schema_rejection():
    import pandas as pd
    p = SensorPreprocessor().fit(pd.DataFrame({'a':[1.,2.], 'b':[np.nan,np.nan]}))
    try: p.transform(pd.DataFrame({'a':[1.]}))
    except ValueError: return
    assert False
