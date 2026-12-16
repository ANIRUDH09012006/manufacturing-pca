# Upgrade backlog

- Full Streamlit visualization suite: add variance/reconstruction/classifier charts and empty-state coverage; verify against saved run artifacts.
- Public-data checksum/source manifests and extended benchmark grids; execute from a clean environment.
- Optional bootstrap confidence intervals and richer reporting; test deterministic seeds and JSON validity.

Dependencies: Plotly/Streamlit are listed; real UCI data is locally available. Completion requires implementation, execution, and artifact review.

Advanced scope pending: SHAP failure explanations, MLflow experiment tracking, FastAPI inference endpoints, and Docker build/runtime verification. The held-out benchmark does not imply production readiness or actual failure prediction in a factory.
