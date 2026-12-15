import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataprep import engineer_features, load_and_clean
from modeling_final import (
    RANDOM_SEED,
    TARGET,
    build_feature_frame,
    build_hgb_pipeline,
    build_rf_regressor_pipeline,
    get_feature_lists,
)

TRAIN_PATH = "data/raw/training_set.csv"
TEST_PATH = "data/raw/kaggle_test_X.csv"
SAMPLE_SUBMISSION_PATH = "data/raw/sample_submission.csv"
SUBMISSION_OUT_PATH = "outputs/submission.csv"

# Training-target reference stats for the sanity check below.
TRAIN_TARGET_MEAN = 74_850
TRAIN_TARGET_MEDIAN = 55_898


def main():
    np.random.seed(RANDOM_SEED)

    train = engineer_features(load_and_clean(TRAIN_PATH))
    test = engineer_features(load_and_clean(TEST_PATH))
    train["is_approved"] = (train[TARGET] > 0).astype(int)

    numeric_cols, low_card_cat_cols, high_card_col = get_feature_lists(train)
    X_train = build_feature_frame(train)
    X_test = build_feature_frame(test)

    approved_mask = (train[TARGET] > 0).to_numpy()
    y_approved = train["is_approved"].to_numpy()
    ratio_train = (train[TARGET] / train["requested_amount_aud"]).to_numpy()
    requested_test = test["requested_amount_aud"].to_numpy()

    print("Refitting Stage 1 (HistGradientBoostingClassifier) on all labelled rows...")
    stage1 = build_hgb_pipeline(numeric_cols, low_card_cat_cols, high_card_col)
    stage1.fit(X_train, y_approved)
    approval_proba_test = stage1.predict_proba(X_test)[:, 1]

    print("Refitting Stage 2 (RandomForestRegressor) on approved rows only...")
    stage2 = build_rf_regressor_pipeline(numeric_cols, low_card_cat_cols, high_card_col)
    stage2.fit(X_train.loc[approved_mask], ratio_train[approved_mask])
    pred_ratio_test = stage2.predict(X_test)

    pred_amount = approval_proba_test * requested_test * pred_ratio_test
    n_clipped = int((pred_amount < 0).sum())
    pred_amount = np.clip(pred_amount, 0, None)

    sample_submission = pd.read_csv(SAMPLE_SUBMISSION_PATH)
    submission = pd.DataFrame({
        "application_id": test["application_id"].to_numpy(),
        "sanctioned_amount_aud": pred_amount,
    })
    submission = submission[list(sample_submission.columns)]

    assert list(submission.columns) == list(sample_submission.columns), "column mismatch vs sample_submission"
    assert len(submission) == 10000, f"expected 10000 rows, got {len(submission)}"
    assert submission["sanctioned_amount_aud"].isna().sum() == 0, "found NaNs in predictions"
    assert (submission["sanctioned_amount_aud"] < 0).sum() == 0, "found negative predictions"

    os.makedirs("outputs", exist_ok=True)
    submission.to_csv(SUBMISSION_OUT_PATH, index=False)

    print()
    print("=" * 100)
    print("SUBMISSION SANITY CHECKS")
    print("=" * 100)
    print(f"row count            = {len(submission)}  (expected 10000)")
    print(f"columns              = {list(submission.columns)}  (sample_submission: {list(sample_submission.columns)})")
    print(f"NaNs in target col   = {submission['sanctioned_amount_aud'].isna().sum()}")
    print(f"negatives clipped    = {n_clipped}  (pre-clip; should be 0 given RF's convex-hull ratio predictions)")
    print(f"negatives in output  = {(submission['sanctioned_amount_aud'] < 0).sum()}")

    print()
    print("=" * 100)
    print("HEAD")
    print("=" * 100)
    print(submission.head(10).to_string(index=False))

    print()
    print("=" * 100)
    print("SUMMARY STATS (sanctioned_amount_aud predictions)")
    print("=" * 100)
    print(submission["sanctioned_amount_aud"].describe().to_string())
    print(f"n_zeros (predicted ~0, i.e. hard decline signal) = {(submission['sanctioned_amount_aud'] < 1.0).sum()}")

    pred_mean = submission["sanctioned_amount_aud"].mean()
    pred_median = submission["sanctioned_amount_aud"].median()
    print()
    print("=" * 100)
    print("DISTRIBUTION SANITY CHECK vs training target (STATUS.md)")
    print("=" * 100)
    print(f"train target   mean=${TRAIN_TARGET_MEAN:,.0f}   median=${TRAIN_TARGET_MEDIAN:,.0f}")
    print(f"test predicted mean=${pred_mean:,.0f}   median=${pred_median:,.0f}")
    mean_ratio = pred_mean / TRAIN_TARGET_MEAN
    median_ratio = pred_median / TRAIN_TARGET_MEDIAN
    print(f"mean ratio (pred/train)   = {mean_ratio:.3f}")
    print(f"median ratio (pred/train) = {median_ratio:.3f}")
    sane = 0.8 <= mean_ratio <= 1.2 and 0.8 <= median_ratio <= 1.2
    print(f"sane (both ratios within 0.8-1.2x train)? {'YES' if sane else 'NO -- investigate'}")

    print(f"\nSaved to {SUBMISSION_OUT_PATH}")


if __name__ == "__main__":
    main()
