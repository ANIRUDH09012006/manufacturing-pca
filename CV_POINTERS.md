# Manufacturing PCA — CV pointers

**Title:** Industrial Manufacturing PCA and Quality Classification

**Description:** Built a reproducible PCA pipeline for UCI SECOM semiconductor sensor data with train-only preprocessing and downstream quality checks.

- Reduced 468 cleaned sensor features to 163 PCA components, achieving 65.17% PCA-only dimensionality reduction while retaining 95.07% training variance, by median-imputing, removing non-informative sensors, standardizing and fitting full-SVD PCA.
- Generated a held-out reconstruction MSE of 8539.0788 on 314 test rows by applying the train-derived PCA basis without test leakage.
- Compared full standardized features with 163 principal components using balanced accuracy, macro-F1, failure precision/recall and PR-AUC; PCA test balanced accuracy was 0.544 versus 0.568 for the full baseline.

**Stack:** Python 3.11, pandas, NumPy, scikit-learn, SciPy, pytest, Streamlit/Plotly scaffold.

## Advanced benchmark CV options

- Compressed 468 cleaned dimensions to 40 latent features (91.45% fewer) using a CPU PyTorch autoencoder fitted on 939 training observations.
- Compared 12 representation/classifier pairs on 314 held-out UCI SECOM observations using six feature representations and two failure classifiers.
- Measured 0.2694 average precision versus 0.1383 for the full-input random forest, using 40 training-selected tree-importance features; default-threshold balanced accuracy remained 0.50.
- Verified the train-only PCA, feature selection and CPU autoencoder pipeline with 7 passing tests, including a regression against raw-column slicing.
