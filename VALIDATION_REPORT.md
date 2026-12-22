# Validation report

Public UCI SECOM run completed. Dataset: 1,567 rows, 590 raw features, 468 retained after training-derived cleaning, 939 train and 314 test rows in the current run. Tests: 4 passed. PCA and classifier metrics are in `outputs/runs/*-public_data/metrics.json`; raw data is excluded from Git.

## Advanced upgrade

The old classifier field called `pca_scores` previously evaluated a slice of the standardized columns rather than PCA scores. The evaluation now consumes the training-fitted PCA transform (both train and test). Re-running UCI SECOM preserves 163 components, 65.17% reduction from 468 cleaned features, 95.07% training variance, and 8,539.08 held-out standardized reconstruction MSE. The corrected model's held-out balanced accuracy was 0.54404 vs 0.56785 for the all-feature baseline. Average precision was 0.12155 vs 0.12194. No improved fault detection is claimed from ordinary PCA. The original numbers are preserved in Git history but the old interpretation is superseded.

The advanced benchmark compares the fixed set of six representations on 939 training and 314 held-out records from 1,567 public UCI SECOM observations. Failure is the positive class. The unused validation partition was never used to choose model parameters. This is a single-seed stratified random holdout, not evidence of production performance or a future process forecast. No oversampling or threshold optimization used. The `advanced_metrics.json` artifact reports all timings, reconstruction and classification metrics; the test-set scores are comparisons, not validation-based model selection.

## FastAPI verification

Eight automated tests passed, including inference and validation for wrong field counts and entirely missing input. A separate in-process TestClient smoke benchmark returned 100/100 HTTP 200 on held-out SECOM records (no exact duplicate rows in the source). Median 18.52 ms, p95 32.90 ms on this machine; excludes model fitting (app creation 0.582 s) and real networking. Not a production load or calibration claim.

## Cloud replay and inference explanations

Official UCI SECOM replay on Python 3.12.14 and scikit-learn 1.5.2 reproduced
468 cleaned sensor columns, 163 PCA components, 65.17094% dimensionality
reduction and 95.07480% training variance. The CPU Torch 2.6.0 benchmark
completed all six representations by two classifiers. It used the original
seed-42 split of 939 training and 314 held-out rows.

The local API uses a separate PCA model with up to 40 components. Its
`/explain` endpoint returns SHAP contributions in logit units of the
positive failure class. Each PC describes a component score after the
training-fitted preprocessing. An explanation describes the model output.
Raw readings stay out of the tracking log.
The `/model` endpoint now reports a versioned local-serving manifest with
ordered raw and retained feature names, positive label, split seed and hash,
input checksums, estimator, reducer and component count. `/health`,
`/predict` and `/explain` refer to the same model ID. A fresh held-out
SECOM replay found zero difference between direct fitted-object and HTTP
probabilities, and saved the manifest in local MLflow run
`0007eddfce024cb4b97afab9ffbe954b`. The manifest contains no row data.
The benchmark CLI now writes schema v3 manifests and separate IDs for its
full-feature and PCA logistic configurations, and the dashboard labels
their comparison with those IDs. It rejects a v3 metrics file that does not
match its manifest. The served `/explain?top_k=3` response reports the
remaining component contribution explicitly. The clean suite passed 13
tests, including empty and mismatched dashboard runs and partial or extreme
sensor readings.
The final [container run](https://github.com/ANIRUDH09012006/manufacturing-pca/actions/runs/50931057241)
also matched an independently fitted host prediction on the same fixture
row within `1e-6`, checked the model ID, rejected invalid input and survived
a restart. The accessible CV implementation plan is complete. Factory data
validation and deployment outside this local benchmark are separate future
work, not claims made here.
The endpoint also folds the PCA and logistic coefficients into contributions
for the retained, training-imputed standardized sensors. These contributions
sum with their own training-mean baseline to the same logit. They describe
the fitted model's arithmetic, not a physical cause of a fault. Sensors
dropped as empty or constant have no contribution.

```bash
python -m pip install -r requirements.txt -r requirements-serving.txt -r requirements-explain.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m src.explain_replay --data data/raw --tracking outputs/mlruns
python -m pytest -q
```

The replay exercised a held-out row through the prediction and explanation
endpoints and reloaded the saved MLflow parameters and metrics. It verified
both the SHAP sum and the link between the logit and served score. All nine
tests passed with the optional dependencies installed.
The fresh held-out replay logged run `3bf95b1203a4409d810588bb87f56e3e`
locally. Its PC SHAP additivity error was `3.33e-16` and its sensor
decomposition error was `2.22e-16`. The returned failure probability was
`0.7049291425`. The 11-test suite passed after adding the sensor check.

### Artifact dashboard

The dashboard verified the generated run artifacts and opened a legacy run
without variance and loadings files. The full suite passed 11 tests. The
optional 1,000-replicate seed-42 paired bootstrap gives a 95% percentile
interval of approximately [-0.0351, 0.0468] for the PCA-minus-full average
precision difference, using class-stratified resampling on the original
held-out records. This interval describes the fixed fitted classifiers and
test sample.

The fixture inference image passed the latest
[GitHub Actions smoke test](https://github.com/ANIRUDH09012006/manufacturing-pca/actions/runs/50925266129).
The check built the image, mounted generated fixture inputs, called
the prediction and explanation endpoints through HTTP, reproduced the
served logit from both PC and sensor contributions, rejected an invalid
request and returned the same explanation after a container restart.

### Separate benchmark forest explanation

`python -m src.tree_explain_replay --data data/raw --out outputs/tree-explanation.json`
rebuilds the advanced benchmark's 40-sensor tree-importance representation
and its 100-tree random forest on the original split. The fresh SECOM replay
reproduced the benchmark's held-out average precision exactly at
`0.2694251250895287`. TreeSHAP reported class order `[-1, 1]`, class-1
probability scale, a baseline of `0.4971460829` and a prediction of `0.09`
for the first held-out row. The full contribution sum had additivity error
`3.61e-12`; the top ten contributions plus an explicit residual also
reconstructed the probability. This forest is a separate model from the
40-PC logistic service. Sensor contributions describe model arithmetic,
not physical causes of failure. The 12-test suite passed after the addition.
