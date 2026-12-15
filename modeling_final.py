import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_SEED = 42
TARGET = "sanctioned_amount_aud"
EXCLUDE_ALWAYS = ["application_id", TARGET, "application_date", "is_approved", "property_ref"]
HIGH_CARD_COL = "branch_id"


def get_feature_lists(df):
    """Split feature columns (everything except EXCLUDE_ALWAYS) into
    numeric columns and low-cardinality categorical columns. branch_id is
    reported separately since it gets its own (frequency) encoding."""
    feature_cols = [c for c in df.columns if c not in EXCLUDE_ALWAYS]
    numeric_cols, low_card_cat_cols = [], []
    for c in feature_cols:
        if c == HIGH_CARD_COL:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            numeric_cols.append(c)
        else:
            low_card_cat_cols.append(c)
    return numeric_cols, low_card_cat_cols, HIGH_CARD_COL


def build_feature_frame(df):
    """Feature matrix for both stages. Each pipeline encodes it itself."""
    return df.drop(columns=[c for c in EXCLUDE_ALWAYS if c in df.columns])


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Map a categorical column to its relative frequency, learned only on
    the data passed to fit(). Unseen categories at transform time map to 0."""

    def fit(self, X, y=None):
        s = pd.Series(np.asarray(X).ravel())
        self.freq_map_ = s.value_counts(normalize=True).to_dict()
        return self

    def transform(self, X):
        s = pd.Series(np.asarray(X).ravel())
        return s.map(self.freq_map_).fillna(0.0).to_numpy().reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(["branch_id_freq"])


class NativeCategoricalPreprocessor(BaseEstimator, TransformerMixin):
    """HGB preprocessor: numeric columns pass through with NaNs kept,
    low-card categoricals stay pandas category dtype (categories fixed at
    fit time), branch_id is frequency-encoded."""

    def __init__(self, numeric_cols, low_card_cat_cols, high_card_col=HIGH_CARD_COL):
        self.numeric_cols = numeric_cols
        self.low_card_cat_cols = low_card_cat_cols
        self.high_card_col = high_card_col

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.freq_map_ = X[self.high_card_col].astype(str).value_counts(normalize=True).to_dict()
        self.cat_categories_ = {
            c: pd.Index(X[c].astype("category").cat.categories) for c in self.low_card_cat_cols
        }
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = pd.DataFrame(index=X.index)
        for c in self.numeric_cols:
            out[c] = X[c].astype(float)
        for c in self.low_card_cat_cols:
            out[c] = pd.Categorical(X[c], categories=self.cat_categories_[c])
        out[f"{self.high_card_col}_freq"] = (
            X[self.high_card_col].astype(str).map(self.freq_map_).fillna(0.0)
        )
        return out


def _tree_ohe_preprocessor(numeric_cols, low_card_cat_cols, high_card_col):
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), low_card_cat_cols),
        ("branch_freq", FrequencyEncoder(), [high_card_col]),
    ])


def build_hgb_pipeline(numeric_cols, low_card_cat_cols, high_card_col=HIGH_CARD_COL):
    """Stage 1: approval classifier."""
    pre = NativeCategoricalPreprocessor(numeric_cols, low_card_cat_cols, high_card_col)
    clf = HistGradientBoostingClassifier(
        categorical_features="from_dtype", random_state=RANDOM_SEED, max_iter=300
    )
    return Pipeline([("prep", pre), ("clf", clf)])


def build_rf_regressor_pipeline(numeric_cols, low_card_cat_cols, high_card_col=HIGH_CARD_COL):
    """Stage 2: ratio regressor. n_jobs=1 so RandomForest fits reproduce
    byte-identically (threaded fitting was non-deterministic on the
    development machine even with random_state fixed)."""
    pre = _tree_ohe_preprocessor(numeric_cols, low_card_cat_cols, high_card_col)
    reg = RandomForestRegressor(
        n_estimators=300, random_state=RANDOM_SEED, n_jobs=1, min_samples_leaf=2
    )
    return Pipeline([("prep", pre), ("reg", reg)])
