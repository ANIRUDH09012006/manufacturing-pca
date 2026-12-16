# Status

Phase: fixture and public-data core pipeline verified.

Public UCI data: downloaded from the official UCI SECOM source and processed successfully; source license is CC BY 4.0. Full dashboard and PCA artifact gates are in progress.

Latest verification: `.venv/Scripts/python.exe -m pytest -q` -> 4 passed. Public run: 590 raw features, 468 cleaned features, k=163 at 95.07% training variance retained; PCA-only reduction 65.17%. Explained-variance/loadings tables and artifact-backed Streamlit dashboard added.
