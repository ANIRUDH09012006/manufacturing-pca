# Manufacturing PCA progress

| Feature | Verification | Evidence |
|---|---|---|
| Actual PCA classifier scores, training-only basis | Synthetic regression and real UCI rerun | metrics.json |
| Linear and RBF kernel PCA, supervised MI and tree selection | Held-out comparison, deterministic fixture | advanced_metrics.json |
| CPU PyTorch autoencoder | Fixture smoke test and public-data run | advanced_metrics.json |
| Logistic and random-forest failure models | Held-out metrics for all representations | advanced_metrics.json |
| Timings and process high-water RSS | Measured, machine-specific | advanced_metrics.json |
| FastAPI health/predict | Request validation unit test and 100 held-out requests | serving_metrics.json |
| SHAP, MLflow, Docker | Pending | UPGRADE_BACKLOG.md |
