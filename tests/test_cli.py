import json
from pathlib import Path
from src.cli import run

def test_cli_run_writes_contract(tmp_path: Path):
    run_dir = run("fixture", tmp_path / "data", tmp_path / "runs")
    assert json.loads((run_dir / "manifest.json").read_text())["status"] == "PASS"
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "report.md").exists()


def test_dashboard_loads_pca_artifacts_and_handles_legacy_run(tmp_path, monkeypatch):
    import pandas as pd
    from streamlit.testing.v1 import AppTest

    root = tmp_path / 'runs'
    current = run('fixture', tmp_path / 'data', root)
    legacy = root / 'legacy'
    legacy.mkdir()
    for filename in ('manifest.json', 'metrics.json'):
        (legacy / filename).write_bytes((current / filename).read_bytes())
    variances = pd.read_csv(current / 'explained_variance.csv')
    k = json.loads((current / 'metrics.json').read_text())['k']
    assert variances.loc[k - 1, 'cumulative_ratio'] >= .95
    assert set(pd.read_csv(current / 'reconstruction_by_split.csv').split) == {'train', 'validation', 'test'}

    monkeypatch.setenv('SECOM_RUNS', str(root))
    page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=30).run()
    assert not page.exception
    assert page.info
    page.sidebar.selectbox[0].select_index(1).run()
    assert not page.exception
    assert not page.info
    assert page.metric[2].value == str(k)
