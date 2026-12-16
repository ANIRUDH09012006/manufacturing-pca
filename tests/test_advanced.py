from src.advanced import run
from src.io import make_fixture

def test_advanced_methods_report_heldout_metrics(tmp_path):
    make_fixture(tmp_path)
    metrics = run(tmp_path, k=5)
    assert set(metrics['representations']) == {'full','pca','kernel_pca','mutual_information','tree_importance'}
    assert metrics['train_rows'] + metrics['heldout_rows'] < metrics['rows']
    for name,row in metrics['representations'].items():
        if name != 'full':
            assert row['columns'] == 5
        for model in row['models'].values():
            assert 0 <= model['average_precision'] <= 1
            assert model['test_batch_inference_s'] >= 0

def test_cpu_autoencoder_on_fixture(tmp_path):
    import pytest
    pytest.importorskip('torch')
    make_fixture(tmp_path)
    entry=run(tmp_path,k=5,use_torch=True)['representations']['autoencoder']
    assert entry['columns'] == 5
    assert entry['reconstruction_mse'] > 0
