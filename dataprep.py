import numpy as np
import pandas as pd

SENTINEL_MISSING_COLS = ["existing_repayments_aud", "has_co_applicant", "property_value_aud"]
DROP_COLS = ["property_age_years", "monthly_income_aud"]
# Flag names match the project specs, not always "<col>_missing".
# Split into two maps because the extra flags are added later, after the
# calendar features, so that the returned column order stays unchanged.
MISSINGNESS_FLAG_COLS = {
    "credit_rating": "credit_rating_missing",
    "annual_income_aud": "annual_income_missing",
    "employment_sector": "employment_sector_missing",
}
EXTRA_MISSINGNESS_FLAG_COLS = {
    "dependants_count": "dependants_missing",
    "income_consistency": "income_consistency_missing",
    "property_area": "property_area_missing",
}
CATEGORICAL_ID_COLS = ["property_ref", "branch_id"]

TARGET_DERIVED_COLS = ["sanctioned_amount_aud", "is_approved", "sanction_ratio", "haircut_class"]

RARE_OCCUPATIONS = {"proprietor", "no_employment", "parental_leave", "student"}
RARE_OCCUPATION_LABEL = "other"

COAPP_SOLO = "solo"
COAPP_JOINT = "joint"
COAPP_UNKNOWN = "unknown"

CREDIT_CLIFF = 650
CREDIT_HIGH = 850
INCOME_OUTLIER_AUD = 20_000


def load_and_clean(path):

    #Missingness flags for credit_rating / annual_income_aud / employment_sector
#are computed on the original NaNs, before income is recovered from the
#mislabeled property_age_years duplicate.

    df = pd.read_csv(path)
    for col, flag_name in MISSINGNESS_FLAG_COLS.items():
        df[flag_name] = df[col].isna().astype(int)
    fill_mask = df["annual_income_aud"].isna() & df["property_age_years"].notna()
    df.loc[fill_mask, "annual_income_aud"] = df.loc[fill_mask, "property_age_years"]

    for col in SENTINEL_MISSING_COLS:
        df.loc[df[col] == -999, col] = np.nan

    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    df["application_date"] = pd.to_datetime(df["application_date"], format="%d/%m/%Y")
    df["application_month"] = df["application_date"].dt.month
    df["application_quarter"] = df["application_date"].dt.quarter
    df["application_year"] = df["application_date"].dt.year

    for col in CATEGORICAL_ID_COLS:
        df[col] = df[col].astype(str).astype("category")

    for col, flag_name in EXTRA_MISSINGNESS_FLAG_COLS.items():
        df[flag_name] = df[col].isna().astype(int)

    df["has_co_applicant"] = pd.Categorical(
        np.select(
            [df["has_co_applicant"] == 0, df["has_co_applicant"] == 1],
            [COAPP_SOLO, COAPP_JOINT],
            default=COAPP_UNKNOWN,
        ),
        categories=[COAPP_SOLO, COAPP_JOINT, COAPP_UNKNOWN],
    )
    df["occupation_class"] = df["occupation_class"].where(
        ~df["occupation_class"].isin(RARE_OCCUPATIONS), RARE_OCCUPATION_LABEL
    )
    return df


def engineer_features(df):
    #Add derived features to an already-cleaned dataframe.
    #Ratio features map a zero denominator to NaN before dividing, so a bad
    #row produces NaN rather than inf.
    df = df.copy()

    safe_property_value = df["property_value_aud"].replace(0, np.nan)
    df["loan_to_value"] = df["requested_amount_aud"] / safe_property_value

    safe_annual_income = df["annual_income_aud"].replace(0, np.nan)
    df["debt_to_income"] = df["existing_repayments_aud"] / safe_annual_income

    credit = df["credit_rating"]
    df["credit_below_650"] = (credit.notna() & (credit < CREDIT_CLIFF)).astype(int)
    df["credit_850_plus"] = (credit.notna() & (credit >= CREDIT_HIGH)).astype(int)

    df["solo_and_risk_review"] = (
        (df["has_co_applicant"].astype(str) == COAPP_SOLO) & (df["risk_review_flag"] == 1)
    ).astype(int)

    df["annual_income_log"] = np.log1p(df["annual_income_aud"])
    df["annual_income_outlier"] = (df["annual_income_aud"] > INCOME_OUTLIER_AUD).astype(int)

    return df


if __name__ == "__main__":
    train_path = "data/raw/training_set.csv"

    raw = pd.read_csv(train_path)
    cleaned = load_and_clean(train_path)
    featured = engineer_features(cleaned)

    print(f"raw:      {raw.shape}")
    print(f"cleaned:  {cleaned.shape}")
    print(f"featured: {featured.shape}")
    print(f"annual_income_aud missing: raw={raw['annual_income_aud'].isna().sum()} "
          f"-> after recovery={cleaned['annual_income_aud'].isna().sum()}")

    new_cols = [
        "dependants_missing", "income_consistency_missing", "property_area_missing",
        "has_co_applicant", "occupation_class",
        "credit_below_650", "credit_850_plus", "solo_and_risk_review",
        "annual_income_log", "annual_income_outlier",
    ]
    print("\nNew/changed column non-null counts (of", len(featured), "rows):")
    for col in new_cols:
        assert col in featured.columns, f"missing expected column: {col}"
        print(f"  {col:28s} non-null={featured[col].notna().sum():6d}")

    print("\nhas_co_applicant levels:", featured["has_co_applicant"].value_counts(dropna=False).to_dict())
    print("occupation_class levels:", featured["occupation_class"].value_counts(dropna=False).to_dict())

    leaked = [c for c in TARGET_DERIVED_COLS if c in featured.columns and c != "sanctioned_amount_aud"]
    assert not leaked, f"target-derived column(s) leaked into features: {leaked}"
    print(
        "\nLeakage guard OK: none of",
        [c for c in TARGET_DERIVED_COLS if c != "sanctioned_amount_aud"],
        "present (sanctioned_amount_aud itself is the raw target column, expected on the train file only).",
    )
