# Industrial Manufacturing Data Analytics & Dimensionality Reduction
**Implementation specification v1.0 · Project 01 · repository: manufacturing-pca**

> Copy this whole file into the project root as README.md and give it to the coding model. Everything below is a build instruction, not a claim that work has been completed.

## 1. Mind map and aim

```text
UCI SECOM sensor matrix + separate quality labels
  → immutable raw files → schema/quality audit → reproducible split
  → median imputation → nonconstant sensor filtering → standardization
  → full-SVD PCA → variance-based component selection → transform
  → reconstruction + quality-classification comparison → metrics + dashboard
```

Manufacturers collect redundant, correlated sensor signals. Reduce the dimensionality of the process-monitoring matrix while preserving useful information for downstream analysis. This is an independently motivated exploration of industrial automation, not a replication of proprietary BHEL data. CV Pack, page 206, reports 64% dimensionality reduction using PCA (R) in PV-cell production. Our benchmark is 64% reduction at >=95% training explained variance, plus held-out reconstruction and classification checks. These may not both be achieved; the test determines the result. The original solar efficiency and production cost figures are out of scope.

## Execution contract for the coding agent (read before writing code)

You are the implementer, not the architect. Follow project-specific settings when they differ from a shared default. At the beginning of each coding session, inspect existing files and STATUS.md; preserve working code, run the next outstanding gate, and write all required source files rather than returning pseudocode. Use the exact public interfaces and artifacts listed below; if a spec requires a minor implementation detail not explicitly named, choose the simplest deterministic implementation that satisfies its tests and document the decision. Treat this document as the authoritative task specification. Implement the required MVP in the stated order. Do not silently change the dataset, split, metric, algorithm, requirements, or deliverable format. If a required source is inaccessible, implement and test the offline fixtures, mark the real-data stage BLOCKED, provide the exact acquisition instruction, and do not invent results. Do not ask for decisions already fixed here. Ask only for unavailable inputs, permission, or an incompatibility that cannot be resolved safely. Optional features are not release blockers and must not delay the core pipeline.

### Global constraints and engineering conventions

- Target a normal Windows 10/11 or Linux laptop, Python 3.11 (64-bit), CPU only, 4+ logical cores, approximately 8 GB RAM; C++ project uses C++17. No billing, credits, keys, commercial API, mandatory GPU, cloud deployment, or paid service. Internet is needed once for public data/dependency/model downloads; all subsequent processing works locally. Manual download is acceptable. Respect source licenses, attribution, and terms; no secret keys, scraped paywalls, or private company data.
- Default project directory is the exact slug in this spec. Each project is independently runnable, with its own virtual environment and Git repository. Never depend on another project being installed. Path handling with pathlib or std::filesystem; relative to repo root, not a hard-coded user's home path. UTF-8. On Windows execute commands in PowerShell; use quoted paths and python -m forms. Avoid admin privileges.
- Data policy: raw sources are immutable. Write derived data to data/processed or outputs only; gitignore .venv, raw/cache data, models/weights, generated large files, .env, and personal details. Keep compact fixtures, source manifest, code, config, tests, small example outputs. Do not redistribute third-party data/models unless license permits. No real personally identifying healthcare or customer data. Do not upload input data externally.
- Reproducibility: seed 42 unless stated otherwise. Store model parameters, row counts at every filter, data split definitions, SHA-256 inputs, code revision (or unknown), OS, CPU, RAM if known, dependency versions and wall-clock measurements. Save every run in outputs/runs/<run_id>/, with run_id UTC YYYYMMDDTHHMMSSZ plus a unique suffix. Do not overwrite prior run. JSON must be valid (no NaN/Infinity; use null). CSV headers stable. Numeric metrics include units and denominator.
- For Python use explicit typing of public functions, docstrings with inputs/outputs, logging, clear user-facing error and nonzero exit status on invalid data, bounded memory, zero silent exception handlers. Keep business logic out of UI; UI invokes functions or reads verified artifacts. All dependency installs stay in .venv. Commit requirements.txt (initial tested version set listed per project) and create requirements-lock.txt using python -m pip freeze after a working installation. If a compatible patch is needed, record the reason in CHANGELOG.md; don't silently change library algorithms.
- CPU default max four workers; avoid concurrent model jobs and oversubscription. Set OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=4, MKL_NUM_THREADS=4 before importing numeric packages if applicable (or use threadpoolctl); offer --threads 1..4. Free disk check before large download; no unlimited retries, huge model downloads or full-corpus RAM loading. Record actual resource usage/time; estimates are not claims.
- Every stage writes explicit artifacts. Validate schemas, ranges, foreign keys/duplicate rules where applicable; don't mix fixtures with real-data outputs. A test fixture may demonstrate logic only, never a CV-scale outcome. Distinguish run modes fixture, public_data, and synthetic_benchmark in run metadata and UI.
- For ML fit all preprocessing, feature selection, thresholds, scalers and models using training data only; validation selects configuration; test is held out, never used to optimize. Deduplicate or group BEFORE splitting where indicated. Report both successes and failures. Never tune data, labels, cherry-pick subsets or change the definition of a target to hit a CV number. Report realistic performance with baseline and uncertainty/limitations. No real-world operational cost or user-adoption claims from simulation.
- Use small numbered commits or progress checklist after each gate. Keep STATUS.md updated: phase, PASS/FAIL/BLOCKED, command run, output file, issue, next step. No placeholder code, unimplemented TODO in mandatory paths, fabricated log output, or claiming a test ran when it did not. A blocked data download does not excuse missing fixture tests.

### Standard report contract

Create outputs/runs/<run_id>/manifest.json with at least:
```json
{"run_id":"20261216T120000Z-a1","project":"PROJECT_SLUG","mode":"fixture","seed":42,"started_at_utc":"2026-12-16T12:00:00Z","sources":[{"path":"data/raw/input.csv","sha256":"<computed>","rows":null,"url":"<source>","license":"<verified or unknown>"}],"config":{},"environment":{"python_or_compiler":"<actual>","platform":"<actual>","cpu":"<actual>","threads":4},"status":"PASS|FAIL|BLOCKED"}
```
Create metrics.json, report.md, and any project-specific tables/charts. metrics.json includes actual numeric metrics, metric definition, baseline, sample sizes, split/mode, and whether benchmark target was met (true/false/null). report.md summarizes scope, method, preprocessing, metrics/baselines, checks, failure cases, hardware, elapsed time and limitations, with source attribution. cv_evidence.md includes one to three one-line XYZ bullets (Accomplished X, measured by Y, by doing Z), matched to artifact/metric keys. Only produce achievement language for successfully measured independent runs; otherwise mark as TARGET / NOT YET VERIFIED. The original CV numbers are reference benchmarks only. Do not assert a prior internship, organization deployment or savings.

### Mandatory completion sequence

1. Create repository tree, README with setup/commands, config, .gitignore, STATUS.md, small deterministic fixtures; implement testable modules before UI.
2. Write tests for normal + edge cases before/alongside module implementation; run fixture tests and fix regressions.
3. Implement data adapter and schema checks; acquire real public data where required, generate manifest, validate counts. If source absent, continue fixture development but mark the corresponding experiment blocked.
4. Implement reference/baseline then improved approach; run verification gate; save raw metrics and charts.
5. Connect UI only to tested interfaces; test empty input/error states, restart persistence, and sample workflow. No UI hard-coded figures.
6. Run complete command suite from clean checkout/environment; generate results and evidence; report exact commands, failures, and limitations. No success claim based solely on compiling or model fit.

**Python setup** (omit for C++): `python -m venv .venv`; Windows PowerShell `.\.venv\Scripts\Activate.ps1` or run `.\.venv\Scripts\python.exe` directly; Linux/macOS `source .venv/bin/activate`; `python -m pip install -r requirements.txt`; `python -m pytest -q`. UI via `python -m streamlit run app.py --server.address 127.0.0.1`. Do not expose the local server publicly.



## 2. Stack, scope and dependency wiring

| Layer | Fixed choice | Reason / integration |
|---|---|---|
| Runtime | Python 3.11 | CPU, cross-platform |
| I/O | pandas 2.2.3, NumPy 1.26.4 | raw whitespace matrix, arrays, CSV |
| ML | scikit-learn 1.5.2, SciPy 1.13.1, joblib 1.4.2 | Pipeline, PCA, logistic regression, serialization |
| Charts | plotly 5.24.1, streamlit 1.40.2 | dashboard reads run artifacts |
| Testing | pytest 8.3.4 | fixtures and invariants |

Use pins in requirements.txt exactly as above and threadpoolctl (transitive). Do not switch to autoencoder, t-SNE, GPU, feature selection supervised by test data, or R. PCA is the central algorithm; use sklearn's full SVD and also explain mathematics in docs/theory.md. No web API. Streamlit is strictly a local visualization layer, no training on refresh.

## 3. Source data and contract

Official [UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom), McCann & Johnston, DOI 10.24432/C54305, CC BY 4.0. Download ZIP via official dataset page (alternative files at https://archive.ics.uci.edu/ml/machine-learning-databases/secom/). Extract only secom.data and secom_labels.data into data/raw. Dataset has 1,567 nominal records; source descriptions differ on 590 vs 591 features (timestamp counted differently). Count actual sensor columns from the file and explicitly report that value. Do NOT use time or class as PCA features. Do not pretend anonymous columns are specific machine sensors. Verify exact downloaded files, license, and checksum; if link fails, give manual instruction.

- secom.data: space-delimited numeric rows, no header, NaN missing; read with pandas.read_csv(sep=r"\s+", header=None, na_values=["NaN","nan","?"]). Name columns sensor_000...sensor_N. Reject ragged data and infinities (report/convert invalid values to missing only by documented rule).
- secom_labels.data: initial integer quality label followed by timestamp; parse each line split(maxsplit=1). Accept -1 pass, +1 fail. Timestamp parse with explicit format (try documented source format, if invalid retain raw timestamp); preserve raw row order. Reject mismatch in row counts/unknown labels. Create row_id integer original row index. Keep label/time isolated.
- data/processed/quality_profile.csv: sensor, missing_count, missing_pct, unique_nonnull, mean, std, min, max (raw audit, not test information used for fitting). Count labels separately. Flag all missing and constant sensors, not automatically dropping rare failure rows.
- Split row indices 80/20 stratified on label, random_state=42. Then divide 80% into 75/25 stratified (60/20/20 overall train/validation/test). Group exact duplicate sensor rows together before splitting if duplicates exist: hash numeric row with canonical NaN marker; use deterministic stratified group split, save deviation in class/size ratios. Use actual split sizes, row IDs, hash groups. Timestamp split optional sensitivity only; primary claim limited to random/group holdout, not forecasting.
- data/processed/splits.csv columns row_id,split,label. Assert no overlap, full coverage, both classes in each partition. For fixtures create 200 rows, 25 sensors, latent factors, missing values, two constant/all-missing sensors, label generated from latent factors. Clearly synthetic. Never present as UCI data.

## 4. Repository layout (create these files)

```text
manufacturing-pca/
  README.md requirements.txt requirements-lock.txt .gitignore STATUS.md config.json
  data/raw/ data/processed/ tests/fixtures/
  src/__init__.py
  src/io.py              # raw parser, metadata, fixture creator
  src/preprocess.py      # fitted sensor mask/imputer/scaler
  src/reduction.py       # PCA and metrics
  src/evaluation.py      # classification + reconstruction checks
  src/plots.py           # saved figures/plot data
  src/report.py          # evidence
  src/cli.py             # main stages
  app.py
  tests/test_io.py test_preprocess.py test_pca.py test_evaluation.py test_cli.py
  docs/theory.md
  outputs/runs/<run_id>/
```

config.json:
```json
{"seed":42,"test_fraction":0.2,"validation_fraction":0.2,"variance_threshold":0.95,"benchmark_reduction_pct":64.0,"variance_grid":[0.8,0.9,0.95,0.99],"logistic_C":1.0,"threads":4}
```

## 5. Implementation interfaces and exact algorithms

### Gate A — ingestion and schema

Implement load_secom(data_path, label_path) -> (X: DataFrame, y: Series, meta: DataFrame). Return aligned indices; assertions on length, shape, types, label set. profile_data(X, y) -> DataFrame plus summary. make_fixture(path, seed) saves files in source format. Split through split_indices(X,y,seed) -> DataFrame. Write audit before preprocessing. No target column in feature matrix. Report raw missing cells, feature count, classes and invalid rows. Test fixture loader and fail on broken rows and invalid labels.

### Gate B — fit preprocessing on training only

Train a reusable class SensorPreprocessor with fit(X_train), transform(X) and attributes raw_columns, retained_after_missing, retained_after_constant, dropped_all_missing, dropped_constant, imputer, selector, scaler. Steps:
1. Remove all-missing features based on training only (record names); reindex other partitions to training order, explicit error for missing/unexpected schema.
2. SimpleImputer(strategy="median") fit on remaining training columns; retain all rows.
3. VarianceThreshold(threshold=0.0) after imputation. Store dropped sensor names. All-constant case raises useful error rather than zero-feature matrix.
4. StandardScaler fit on surviving training values, transform validation/test in same order. Assert finite arrays and shape. Use float64.
5. Save fitted object via joblib to locally trusted model artifact; NEVER load arbitrary user pickle files. Check train standardized nonconstant columns means ~0 and variance ~1 within numerical tolerance.

Let d_raw = raw sensor count; d_clean = nonconstant imputed count. Keep them separate. The denominator for *PCA-only* reduction is d_clean, not d_raw. For end-to-end reduction denominator d_raw. Save preprocessing feature audit, sample counts and duration.

### Gate C — PCA

Fit PCA(svd_solver="full", n_components=None) on standardized training array Z. sklearn computes centered SVD; let Zc=Z - PCA mean, decomposed U S V^T; eigenvalues are S²/(ntrain-1). Principal components are columns of V; sort by descending eigenvalue (sklearn already does). Let cumsum = np.cumsum(explained_variance_ratio_).

Select k = int(np.searchsorted(cumsum, 0.95, side="left")) + 1, clamp to available rank. Use first k scores from fitted full transform. For reconstruction from k scores, multiply by pca.components_[:k] and add pca.mean_. Do NOT pass a truncated matrix into full-PCA inverse_transform. Use the same train-derived basis for every split. For 80/90/95/99% produce trade-off table; for original benchmark explicitly report k needed for 64% PCA-only reduction (floor(0.36*d_clean), at least 1), achieved retained variance; if impossible state why. Do not force 64% as final chosen k.

Metrics (percentage units):
- pca_reduction_pct = 100*(d_clean-k)/d_clean.
- total_reduction_pct = 100*(d_raw-k)/d_raw.
- training_variance_retained_pct = 100*sum(ratio[:k]).
- test_reconstruction_mse = mean((Z_test - reconstructed_test)**2).
- test_reconstruction_explained_fraction = 1 - sum((Z_test - recon)**2)/sum((Z_test - pca.mean_)**2) if denom >0; can be negative, report as is; not training explained variance.
- k, per-split row counts, train fit duration, transform time, explained variance grid.
- PCA loadings: for each of first 5 components report top 10 sensors by absolute loading and signed coefficient. Components are linear combinations, not selected individual sensors. No causal claim.

Save pca.joblib, explained_variance.csv (component,individual_ratio,cumulative_ratio), threshold_tradeoff.csv, loadings.csv, split_scores.csv (row_id,split,label,PC1..PCk), reconstruction_by_split.csv; save scree, cumulative-variance with 95% line, PC1/PC2 scatter pass/fail (or message if fewer than 2). No plot with fabricated points.

### Gate D — downstream utility (required, not the PCA target)

Class imbalance: compare fixed LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=42), on full standardized data vs first k PCs. Fit train only, default probability threshold 0.5. Report validation & test balanced_accuracy, macro_f1, failure precision, failure recall, PR-AUC (average_precision_score with +1 mapped 1), confusion matrix and training time. Also majority baseline from train. Do not report accuracy without class prevalence. Calculate difference in balanced accuracy (percentage points) and PR-AUC; warn if decline >5 percentage points, not a failed release. Optional bootstrap 500 stratified test resamples with fixed seed for PR-AUC and balanced accuracy CIs; label limitations. Do not claim PCA improves or preserves predictive performance if not measured. Train/test split small; not production fault detector.

### Gate E — dashboard

app.py loads selected run directory's manifest and CSV/JSON (latest only if valid). Sidebar run selector, data origin and pipeline status. Four sections: dataset health (rows, features, missingness, label counts), PCA variance and threshold table, reconstruction & selected loadings, full vs PCA classifier comparison. Show raw and cleaned denominators side by side; chart labels units and splits. Run mode banner fixture/public_data. No fabricated performance numbers or auto-analysis of arbitrary uploaded data. On missing artifacts, display exact CLI command and disable section.

## 6. Tests and release commands

CLI contract (argparse):
```bash
python -m src.cli fixture --out tests/fixtures/generated
python -m src.cli run --mode fixture --data tests/fixtures/generated --config config.json
python -m src.cli run --mode public_data --data data/raw --config config.json
python -m pytest -q
python -m streamlit run app.py --server.address 127.0.0.1
```

run orchestrates all A-D and report; exit nonzero on data/schema/model invariant failure; fixture and public_data separate output IDs.

| Test | Exact check |
|---|---|
| Known matrix | correlated duplicate sensor pairs yield expected rank; manually calculated variance on small example |
| Missing columns | all-missing/constant train feature removed; test extreme value cannot alter fitted median/scale |
| Split leakage | train/validation/test disjoint, labels aligned, duplicate group not split |
| PCA | cumulative ratio nondecreasing, sum <=1+1e-10, chosen k is smallest reaching 95%, retained <=100% |
| Reconstruction | full rank reconstructs centered fixture within 1e-8, low rank MSE finite |
| Feature contract | permuted columns reordered; unexpected/missing columns fail |
| Classifier | correct label map, metrics bounded, zero positive predictions handled |
| End to end | CLI fixture exit 0, manifest matches actual row counts, all required reports written |

Release checklist: actual public data loaded; all tests green; no train/test contamination; PCA-only and total reduction each reported; 95% criterion and test reconstruction reported; classification comparison; report and cv_evidence linked. If public data unavailable, fixture PASS and real benchmark BLOCKED.

## 7. Motivation, evidence and interview preparation

Suggested truthful story: "Inspired by how industrial process sensors create redundant information, I wanted to quantify how much dimensionality can be removed without losing the patterns needed for process monitoring." Connect to your mechanical/automation background, not a claim of working at BHEL.

Decision targets: >=64% PCA-only reduction while retaining >=95% training variance is aspirational; actual result may be lower. Record training variance and holdout test quality together. Sample (fill only from report): "Reduced [d_clean] sensor dimensions to [k] components ([X]% reduction) while retaining [Y]% training variance on [N] industrial observations using PCA." Second: "Benchmarked full-feature and PCA logistic models using held-out balanced accuracy and failure-class recall." Only claim data count used, not downloaded count. Interview docs: covariance, standardization, eigenvectors/SVD, explained variance vs accuracy, PCA vs feature selection, missingness, leakage, class imbalance, reconstruction error and limitations.


## Advanced benchmark (implemented)

Run `python -m src.advanced --data data/raw --out advanced_metrics.json` for raw standardized features, ordinary and RBF kernel PCA, and mutual-information and random-forest-importance feature selection. To also benchmark the CPU PyTorch autoencoder, install `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu` and add `--torch`. Cap BLAS/OMP threads to one for comparability.

Each train-derived representation feeds logistic regression and random forest classifiers; a fixed stratified test set receives no fitting. Reduced representations all use 40 dimensions; see the separate 95%-variance linear PCA path in `src.cli`. The result reports test failure precision, recall, F1, balanced accuracy, average precision (noninterpolated PR summary) and trapezoidal PR-AUC, plus reconstruction MSE where invertible. Inference timing batches both class and probability predictions on represented features and excludes feature transformation. Representation fit/transform timing includes the held-out transform. Peak RSS is process-wide and reported where supported, not by algorithm. Linux/Python 3.12 CPU run uses PyTorch 2.6.0+cpu when enabled. See the checked-in metrics and validation report.

## Local inference API

With the main benchmark dependencies installed, run `python -m pip install -r requirements-serving.txt` then `python -m uvicorn src.api:create_app --factory --host 127.0.0.1 --port 8000`. The factory fits once on only the SECOM training partition; set `SECOM_DATA` to override the default `data/raw`. GET `/health` states input width. POST `/predict` takes `{"sensors":[...]}` in original SECOM order; missing readings are null. Returns a class and an uncalibrated failure score. Interactive schemas are at local `/docs`. This is local portfolio inference, not production monitoring.

### Artifact dashboard and container

The CLI writes variance, loadings, split scores, a threshold table and
reconstruction summaries for the dashboard. Generate a fresh public-data
run with `--bootstrap` for paired test-set uncertainty and saved prediction
scores. Point the dashboard at its run folder with `SECOM_RUNS` or use the
default `outputs/runs`. Older run schemas show missing optional artifacts.

Build and serve the inference model with a local read-only input mount.

```bash
docker build -t manufacturing-pca-inference .
docker run --rm -p 127.0.0.1:8035:8000 -v "$PWD/data/raw:/sensors:ro" manufacturing-pca-inference
```

The input files must be readable by the container user. The CI smoke test
uses generated fixture data and checks the prediction and explanation
endpoints from outside the container.
