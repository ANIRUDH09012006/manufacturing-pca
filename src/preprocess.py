from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler

class SensorPreprocessor:
    def fit(self, X: pd.DataFrame):
        self.raw_columns = list(X.columns)
        self.dropped_all_missing = [c for c in self.raw_columns if X[c].isna().all()]
        cols = [c for c in self.raw_columns if c not in self.dropped_all_missing]
        if not cols: raise ValueError("all sensors are missing")
        self.imputer = SimpleImputer(strategy="median").fit(X[cols])
        arr = self.imputer.transform(X[cols])
        self.selector = VarianceThreshold(0.0).fit(arr)
        self.retained_after_constant = [c for c, keep in zip(cols, self.selector.get_support()) if keep]
        self.dropped_constant = [c for c, keep in zip(cols, self.selector.get_support()) if not keep]
        self.scaler = StandardScaler().fit(self.selector.transform(arr))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if list(X.columns) != self.raw_columns: raise ValueError("unexpected sensor schema")
        cols = [c for c in self.raw_columns if c not in self.dropped_all_missing]
        return self.scaler.transform(self.selector.transform(self.imputer.transform(X[cols])))
