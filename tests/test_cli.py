import json
from pathlib import Path
from src.cli import run

def test_cli_run_writes_contract(tmp_path: Path):
    run_dir = run("fixture", tmp_path / "data", tmp_path / "runs")
    assert json.loads((run_dir / "manifest.json").read_text())["status"] == "PASS"
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "report.md").exists()
