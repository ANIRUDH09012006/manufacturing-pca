from __future__ import annotations
import argparse, json, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from .io import make_fixture, load_secom, profile_data, split_indices
from .preprocess import SensorPreprocessor
from .reduction import fit_pca, reconstruct
from .evaluation import compare_classifiers

def run(mode: str, data: Path, out: Path, seed: int = 42) -> Path:
    started = time.perf_counter()
    if mode == "fixture":
        make_fixture(data, seed)
    X, y, _ = load_secom(data / "secom.data", data / "secom_labels.data")
    splits = split_indices(X, y, seed)
    train, test = splits.split == "train", splits.split == "test"
    prep = SensorPreprocessor().fit(X.loc[train])
    Z = prep.transform(X)
    pca, k = fit_pca(Z[train])
    reconstruction = reconstruct(pca, Z[test], k)
    classifier_metrics = compare_classifiers(Z[train], y[train], Z[test], y[test], k)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-fixture"
    run_dir = out / run_id; run_dir.mkdir(parents=True, exist_ok=False)
    profile_data(X, y).to_csv(run_dir / "quality_profile.csv", index=False)
    splits.to_csv(run_dir / "splits.csv", index=False)
    np.savetxt(run_dir / "test_reconstruction.csv", reconstruction, delimiter=",")
    metrics = {"k": int(k), "raw_features": int(X.shape[1]), "clean_features": int(Z.shape[1]),
               "pca_reduction_pct": float(100*(Z.shape[1]-k)/Z.shape[1]),
               "total_reduction_pct": float(100*(X.shape[1]-k)/X.shape[1]),
               "training_variance_retained_pct": float(100*np.sum(pca.explained_variance_ratio_[:k])),
               "test_reconstruction_mse": float(np.mean((Z[test]-reconstruction)**2)),
               "rows": {"train": int(train.sum()), "test": int(test.sum())},
               "classifier_comparison": classifier_metrics}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    manifest = {"run_id": run_id, "project": "manufacturing-pca", "mode": mode, "seed": seed,
                "started_at_utc": datetime.now(timezone.utc).isoformat(), "config": metrics,
                "environment": {"python": sys.version, "platform": platform.platform()}, "status": "PASS",
                "elapsed_seconds": time.perf_counter()-started}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (run_dir / "report.md").write_text(f"# Manufacturing PCA fixture report\n\nSelected **{k}** components from **{Z.shape[1]}** cleaned sensors; test reconstruction MSE: **{metrics['test_reconstruction_mse']:.6f}**.\n", encoding="utf-8")
    return run_dir

def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fixture"); f.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run"); r.add_argument("--mode", choices=["fixture", "public_data"], required=True); r.add_argument("--data", type=Path, required=True); r.add_argument("--out", type=Path, default=Path("outputs/runs"))
    args = parser.parse_args()
    if args.command == "fixture": make_fixture(args.out); return 0
    print(run(args.mode, args.data, args.out)); return 0

if __name__ == "__main__": raise SystemExit(main())
