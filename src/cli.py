from __future__ import annotations
import argparse, json, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from hashlib import sha256
from .io import make_fixture, load_secom, profile_data, split_indices
from .preprocess import SensorPreprocessor
from .reduction import fit_pca, reconstruct
from .evaluation import compare_classifiers, paired_bootstrap
def run(mode: str, data: Path, out: Path, seed: int = 42, *, bootstrap: bool = False) -> Path:
    started = time.perf_counter()
    if mode == "fixture": make_fixture(data, seed)
    X, y, _ = load_secom(data / "secom.data", data / "secom_labels.data")
    splits = split_indices(X, y, seed); train, test = splits.split == "train", splits.split == "test"
    prep = SensorPreprocessor().fit(X.loc[train]); Z = prep.transform(X)
    pca, k = fit_pca(Z[train]); reconstruction = reconstruct(pca, Z[test], k)
    predictions = {} if bootstrap else None
    classifier_metrics = compare_classifiers(Z[train], y[train], Z[test], y[test], k, pca=pca,
                                             predictions=predictions)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + mode
    run_dir = out / run_id; run_dir.mkdir(parents=True, exist_ok=False)
    profile_data(X, y).to_csv(run_dir / "quality_profile.csv", index=False); splits.to_csv(run_dir / "splits.csv", index=False)
    np.savetxt(run_dir / "test_reconstruction.csv", reconstruction, delimiter=",")
    variance = pca.explained_variance_ratio_
    cumulative = np.cumsum(variance)
    pd.DataFrame({"component": np.arange(1, len(variance) + 1),
                  "individual_ratio": variance, "cumulative_ratio": cumulative}).to_csv(
                      run_dir / "explained_variance.csv", index=False)
    components = [f"PC{i}" for i in range(1, k + 1)]
    loadings = pd.DataFrame(pca.components_[:k].T, columns=components)
    loadings.insert(0, "sensor", prep.retained_after_constant)
    loadings.to_csv(run_dir / "loadings.csv", index=False)
    scores = pca.transform(Z)[:, :k]
    pd.concat([splits, pd.DataFrame(scores, columns=components)], axis=1).to_csv(
        run_dir / "split_scores.csv", index=False)
    joblib.dump(pca, run_dir / "pca.joblib")
    error = np.mean((Z - reconstruct(pca, Z, k)) ** 2, axis=1)
    pd.DataFrame({"split": splits.split, "mse": error}).groupby("split", as_index=False).agg(
        rows=("mse", "size"), mean_mse=("mse", "mean"), median_mse=("mse", "median"),
    ).to_csv(run_dir / "reconstruction_by_split.csv", index=False)
    thresholds = (.8, .9, .95, .99)
    sizes = [min(len(cumulative), int(np.searchsorted(cumulative, x)) + 1) for x in thresholds]
    pd.DataFrame({"target_ratio": thresholds, "components": sizes,
                  "retained_ratio": [cumulative[n - 1] for n in sizes]}).to_csv(
                      run_dir / "threshold_tradeoff.csv", index=False)
    metrics = {"k": int(k), "raw_features": int(X.shape[1]), "clean_features": int(Z.shape[1]), "pca_reduction_pct": float(100*(Z.shape[1]-k)/Z.shape[1]), "total_reduction_pct": float(100*(X.shape[1]-k)/X.shape[1]), "training_variance_retained_pct": float(100*np.sum(pca.explained_variance_ratio_[:k])), "test_reconstruction_mse": float(np.mean((Z[test]-reconstruction)**2)), "rows": {"train": int(train.sum()), "test": int(test.sum())}, "classifier_comparison": classifier_metrics}
    split_digest = sha256((run_dir / "splits.csv").read_bytes()).hexdigest()
    for name, result in classifier_metrics.items():
        reducer_name, dimensions = ('pca', k) if name == 'pca_scores' else ('none', Z.shape[1])
        result['model_id'] = f'{reducer_name}-{dimensions}-balanced-logistic-{split_digest[:16]}'
    if predictions is not None:
        baseline, reduced = predictions["full_standardized"], predictions["pca_scores"]
        metrics["classifier_comparison_uncertainty"] = paired_bootstrap(y[test], baseline, reduced, seed=seed)
        pd.DataFrame({
            "row_id": splits.loc[test, "row_id"].to_numpy(), "label": y[test].to_numpy(),
            "full_label": baseline[0], "full_score": baseline[1],
            "pca_label": reduced[0], "pca_score": reduced[1],
        }).to_csv(run_dir / "heldout_predictions.csv", index=False)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    manifest = {"run_id": run_id, "project": "manufacturing-pca", "mode": mode, "seed": seed, "started_at_utc": datetime.now(timezone.utc).isoformat(), "config": metrics, "environment": {"python": sys.version, "platform": platform.platform()}, "status": "PASS", "elapsed_seconds": time.perf_counter()-started}
    manifest.update(schema_version=3, inputs={
        name: sha256((data / name).read_bytes()).hexdigest()
        for name in ("secom.data", "secom_labels.data")
    }, split_sha256=split_digest, raw_feature_names=prep.raw_columns,
       retained_feature_names=prep.retained_after_constant, positive_label=1,
       model_ids={name: row['model_id'] for name, row in classifier_metrics.items()})
    (run_dir / "report.md").write_text(f"# Manufacturing PCA {mode} report\n\nSelected **{k}** components from **{Z.shape[1]}** cleaned sensors. Held-out standardized reconstruction MSE was **{metrics['test_reconstruction_mse']:.6f}**.\n", encoding="utf-8")
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return run_dir
def main() -> int:
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fixture"); f.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run"); r.add_argument("--mode", choices=["fixture", "public_data"], required=True); r.add_argument("--data", type=Path, required=True); r.add_argument("--out", type=Path, default=Path("outputs/runs"))
    r.add_argument("--bootstrap", action="store_true")
    args = parser.parse_args()
    if args.command == "fixture": make_fixture(args.out); return 0
    print(run(args.mode, args.data, args.out, bootstrap=args.bootstrap)); return 0
if __name__ == "__main__": raise SystemExit(main())
