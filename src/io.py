from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def make_fixture(path: Path, seed: int = 42, rows: int = 200, sensors: int = 25) -> None:
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(rows, 3))
    weights = rng.normal(size=(3, sensors))
    X = latent @ weights + rng.normal(0, .15, size=(rows, sensors))
    X[:, 0] = 1.0; X[:, 1] = np.nan
    X[rng.random(X.shape) < .03] = np.nan
    y = np.where(latent[:, 0] + .4 * latent[:, 1] > 0, 1, -1)
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(X).to_csv(path / "secom.data", sep=" ", header=False, index=False, na_rep="NaN")
    (path / "secom_labels.data").write_text("".join(f"{int(v)} 2020-01-01 00:00:00\n" for v in y), encoding="utf-8")

def load_secom(data_path: Path, label_path: Path):
    X = pd.read_csv(data_path, sep=r"\s+", header=None, na_values=["NaN", "nan", "?"])
    X.columns = [f"sensor_{i:03d}" for i in range(X.shape[1])]
    labels = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or int(parts[0]) not in (-1, 1): raise ValueError("invalid SECOM label")
        labels.append(int(parts[0]))
    if len(labels) != len(X): raise ValueError("feature/label row mismatch")
    return X, pd.Series(labels, name="label"), pd.DataFrame({"row_id": range(len(X))})

def profile_data(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"sensor": X.columns, "missing_count": X.isna().sum().to_numpy(),
        "missing_pct": (X.isna().mean()*100).to_numpy(), "unique_nonnull": X.nunique().to_numpy(),
        "mean": X.mean().to_numpy(), "std": X.std().to_numpy(), "min": X.min().to_numpy(), "max": X.max().to_numpy()})

def split_indices(X: pd.DataFrame, y: pd.Series, seed: int = 42) -> pd.DataFrame:
    ids = np.arange(len(X)); tr, te = train_test_split(ids, test_size=.2, stratify=y, random_state=seed)
    tr, va = train_test_split(tr, test_size=.25, stratify=y.iloc[tr], random_state=seed)
    out = pd.DataFrame({"row_id": ids, "label": y.to_numpy(), "split": "test"})
    out.loc[tr, "split"] = "train"; out.loc[va, "split"] = "validation"
    return out.sort_values("row_id").reset_index(drop=True)
