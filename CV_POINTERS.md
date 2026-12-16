# Manufacturing PCA — CV pointers

**Title:** Industrial Manufacturing PCA and Quality Classification

**Description:** Built a reproducible PCA pipeline for UCI SECOM semiconductor sensor data with train-only preprocessing and downstream quality checks.

- Reduced 590 raw sensors to 163 PCA components, achieving 65.17% PCA-only dimensionality reduction while retaining 95.07% training variance, by median-imputing, removing non-informative sensors, standardizing and fitting full-SVD PCA.
- Generated a held-out reconstruction MSE of 8539.0788 on 314 test rows by applying the train-derived PCA basis without test leakage.
- Compared full standardized features with 163 principal components using balanced accuracy, macro-F1, failure precision/recall and PR-AUC; PCA test balanced accuracy was 0.544 versus 0.568 for the full baseline.

**Stack:** Python 3.11, pandas, NumPy, scikit-learn, SciPy, pytest, Streamlit/Plotly scaffold.
