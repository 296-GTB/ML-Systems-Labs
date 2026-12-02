import hashlib
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
import joblib

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from preprocessing import PercentileClipper

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
OUT = LAB / "results"
DATA = ROOT / "data" / "adult"

OUT.mkdir(exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

NUMERIC = [
    "age", "fnlwgt", "education-num",
    "capital-gain", "capital-loss",
    "hours-per-week"
]

CATEGORICAL = [
    "workclass", "education", "marital-status",
    "occupation", "relationship", "race",
    "sex", "native-country"
]

COLUMNS = [
    "age", "workclass", "fnlwgt", "education",
    "education-num", "marital-status", "occupation",
    "relationship", "race", "sex", "capital-gain",
    "capital-loss", "hours-per-week",
    "native-country", "income"
]

RANGES = {
    "age": (17, 90),
    "hours-per-week": (1, 99),
    "capital-gain": (0, 99999),
    "capital-loss": (0, 4356)
}

ALLOWED = {
    "workclass": (
        "Private,Self-emp-not-inc,Self-emp-inc,"
        "Federal-gov,Local-gov,State-gov,"
        "Without-pay,Never-worked,?"
    ).split(","),
    "education": (
        "Bachelors,Some-college,11th,HS-grad,"
        "Prof-school,Assoc-acdm,Assoc-voc,9th,"
        "7th-8th,12th,Masters,1st-4th,10th,"
        "Doctorate,5th-6th,Preschool,?"
    ).split(","),
    "marital-status": (
        "Married-civ-spouse,Divorced,Never-married,"
        "Separated,Widowed,Married-spouse-absent,"
        "Married-AF-spouse,?"
    ).split(","),
    "occupation": (
        "Tech-support,Craft-repair,Other-service,"
        "Sales,Exec-managerial,Prof-specialty,"
        "Handlers-cleaners,Machine-op-inspct,"
        "Adm-clerical,Farming-fishing,"
        "Transport-moving,Priv-house-serv,"
        "Protective-serv,Armed-Forces,?"
    ).split(","),
    "relationship": (
        "Wife,Own-child,Husband,Not-in-family,"
        "Other-relative,Unmarried,?"
    ).split(","),
    "race": (
        "White,Asian-Pac-Islander,Amer-Indian-Eskimo,"
        "Other,Black,?"
    ).split(","),
    "sex": ["Female", "Male", "?"],
    "native-country": (
        "United-States,Cambodia,England,Puerto-Rico,"
        "Canada,Germany,Outlying-US(Guam-USVI-etc),"
        "India,Japan,Greece,South,China,Cuba,Iran,"
        "Honduras,Philippines,Italy,Poland,Jamaica,"
        "Vietnam,Mexico,Portugal,Ireland,France,"
        "Dominican-Republic,Laos,Ecuador,Taiwan,"
        "Haiti,Columbia,Hungary,Guatemala,Nicaragua,"
        "Scotland,Thailand,Yugoslavia,El-Salvador,"
        "Trinadad&Tobago,Peru,Hong,"
        "Holand-Netherlands,?"
    ).split(","),
    "income": ["<=50K", ">50K", "<=50K.", ">50K."]
}

print("Downloading/loading UCI Adult...", flush=True)

try:
    dataset = fetch_openml(
        data_id=1590,
        as_frame=True,
        cache=False,
        data_home=str(ROOT / "data" / "openml")
    )

    raw = dataset.data.copy()
    raw["income"] = dataset.target
    dataset_source = "OpenML Adult version 2 (ID 1590)"

except Exception as exc:
    print(f"OpenML failed: {exc}")
    print("Downloading original UCI Adult dataset...")

    base_url = (
        "https://archive.ics.uci.edu/"
        "ml/machine-learning-databases/adult/"
    )

    frames = []

    for filename in ["adult.data", "adult.test"]:
        local_file = DATA / filename

        if not local_file.exists():
            import requests

            response = requests.get(
                base_url + filename,
                timeout=60
            )

            response.raise_for_status()
            local_file.write_bytes(response.content)

        frame = pd.read_csv(
            local_file,
            names=COLUMNS,
            header=None,
            skipinitialspace=True,
            comment="|",
            na_values=["?"]
        )

        frames.append(frame)

    raw = pd.concat(frames, ignore_index=True)

    for col in NUMERIC:
        raw[col] = pd.to_numeric(
            raw[col], errors="raise"
        ).astype("int64")

    for col in CATEGORICAL + ["income"]:
        raw[col] = raw[col].astype("category")

    dataset_source = "Original UCI Adult files (OpenML fallback)"

print(f"Dataset source: {dataset_source}")

# Preserve source values without cleaning.
assert set(raw.columns) == set(COLUMNS)

raw = raw[COLUMNS]

raw.to_csv(DATA / "raw_adult.csv", index=False)

print(f"Raw shape: {raw.shape}")

assert raw.shape == (48842, 15)


# Schema and quality validation
checks = []

def validate(check, column, violations, detail=""):
    checks.append({
        "check": check,
        "column": column,
        "violations": int(violations),
        "detail": detail
    })


validate("row_count", "dataset",
         int(len(raw) != 48842), "Expected 48842")

validate("column_count", "dataset",
         int(len(raw.columns) != 15), "Expected 15")

missing_counts = {}

for col in COLUMNS:

    s = raw[col]
    strings = s.astype("string").str.strip()

    missing = s.isna() | strings.eq("?").fillna(False)
    missing_counts[col] = int(missing.sum())

    validate(
        "missing_values", col, missing.sum(),
        "Reported, not silently deleted"
    )

    if col in NUMERIC:
        converted = pd.to_numeric(s, errors="coerce")

        bad_type = (
            (~missing)
            & (
                converted.isna()
                | ((converted % 1) != 0)
            )
        )

        validate(
            "integer_type", col, bad_type.sum(),
            str(s.dtype)
        )

    else:
        validate(
            "category_dtype", col,
            int(not isinstance(s.dtype, pd.CategoricalDtype)),
            str(s.dtype)
        )

        bad = (
            (~missing)
            & (~strings.isin(ALLOWED[col]))
        )

        validate(
            "allowed_category", col, bad.sum(),
            str(sorted(strings[bad].dropna().unique()))
        )

for col, (low, high) in RANGES.items():
    numeric = pd.to_numeric(raw[col], errors="coerce")

    violations = (
        (numeric < low) | (numeric > high)
    ).sum()

    validate(
        "range", col, violations,
        f"Allowed {low} to {high}"
    )

validate(
    "exact_duplicates", "dataset",
    raw.duplicated().sum(),
    "Only training duplicates will be removed"
)

validation = pd.DataFrame(checks)
validation.to_csv(
    OUT / "validation_report.csv", index=False
)

pd.DataFrame({
    "column": COLUMNS,
    "observed_dtype": [
        str(raw[c].dtype) for c in COLUMNS
    ],
    "missing_count": [
        missing_counts[c] for c in COLUMNS
    ]
}).to_csv(
    OUT / "schema_summary.csv", index=False
)


# Duplicate-feature label conflicts
audit = raw.copy()

for col in CATEGORICAL:
    audit[col] = (
        audit[col].astype("string")
        .str.strip()
        .replace("?", pd.NA)
    )

audit["income"] = (
    audit["income"].astype("string")
    .str.strip().str.rstrip(".")
)

features = NUMERIC + CATEGORICAL

groups = audit.groupby(
    features,
    dropna=False,
    observed=True
)["income"]

group_stats = groups.agg(
    label_count="nunique",
    row_count="size"
).reset_index()

conflicts = group_stats[
    group_stats["label_count"] > 1
]

conflicts.to_csv(
    OUT / "duplicate_label_conflicts.csv",
    index=False
)

conflict_groups = len(conflicts)
conflict_rows = int(conflicts["row_count"].sum())

print(f"Conflicting feature groups: {conflict_groups}")
print(f"Rows in conflicting groups: {conflict_rows}")


# Reproducible sample of 50 records for manual inspection.
sample = raw.sample(n=50, random_state=SEED)

sample.to_csv(
    OUT / "audit_sample_50.csv",
    index=True,
    index_label="source_row"
)

audit_review = []

education_map = {
    "Preschool": 1, "1st-4th": 2, "5th-6th": 3,
    "7th-8th": 4, "9th": 5, "10th": 6,
    "11th": 7, "12th": 8, "HS-grad": 9,
    "Some-college": 10, "Assoc-voc": 11,
    "Assoc-acdm": 12, "Bachelors": 13,
    "Masters": 14, "Prof-school": 15,
    "Doctorate": 16
}

for idx, row in sample.iterrows():

    issues = []

    for col, (low, high) in RANGES.items():
        value = row[col]

        if pd.notna(value) and not low <= float(value) <= high:
            issues.append(f"{col}: outside range")

    for col in CATEGORICAL + ["income"]:
        value = row[col]

        if pd.notna(value):
            if str(value).strip() not in ALLOWED[col]:
                issues.append(f"{col}: unknown category")

    expected_edu = education_map.get(str(row["education"]))

    if expected_edu is not None:
        if row["education-num"] != expected_edu:
            issues.append("Education and education-num mismatch")

    if row["fnlwgt"] <= 0:
        issues.append("Nonpositive census weight")

    audit_review.append({
        "source_row": idx,
        "automatic_findings": "; ".join(issues) or "None",
        "manual_review": "PENDING"
    })

review_df = pd.DataFrame(audit_review)

review_df.to_csv(
    OUT / "audit_review_50.csv", index=False
)


# Split before fitting cleaning or transformations.
labels = (
    raw["income"].astype("string")
    .str.strip().str.rstrip(".")
)

assert labels.isin(["<=50K", ">50K"]).all()

train_raw, test_raw = train_test_split(
    raw,
    test_size=0.30,
    stratify=labels,
    random_state=SEED
)

train_before = len(train_raw)

train_raw = train_raw.drop_duplicates()

removed_duplicates = train_before - len(train_raw)

print(f"Training duplicates removed: {removed_duplicates}")

assert len(test_raw) == 14653


def prepare(frame, engineered=False):

    X = frame.drop(columns=["income"]).copy()

    for col in NUMERIC:
        X[col] = pd.to_numeric(
            X[col], errors="coerce"
        )

    for col in CATEGORICAL:
        s = X[col].astype("string").str.strip()

        s = s.replace("?", pd.NA)

        X[col] = s.astype(object).where(
            s.notna(), np.nan
        )

    if engineered:
        X["capital_net"] = (
            X["capital-gain"] - X["capital-loss"]
        )

        X["hours_per_age"] = (
            X["hours-per-week"]
            / (X["age"] - 16).where(X["age"] > 16)
        )

    y = (
        frame["income"].astype("string")
        .str.strip().str.rstrip(".")
        .eq(">50K").astype(int)
    )

    return X, y


def make_preprocessor(engineered):

    numerical_columns = NUMERIC.copy()

    if engineered:
        numerical_columns += [
            "capital_net", "hours_per_age"
        ]

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clip", PercentileClipper()),
        ("scale", StandardScaler())
    ])

    categorical_pipe = Pipeline([
        (
            "impute",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipe, numerical_columns),
        ("categorical", categorical_pipe, CATEGORICAL)
    ])


results = []
processed_path = DATA / "processed_dataset.csv"

for engineered in [False, True]:

    name = "with_features" if engineered else "baseline"

    print(f"\nRunning {name}...", flush=True)

    X_train, y_train = prepare(
        train_raw, engineered
    )

    X_test, y_test = prepare(
        test_raw, engineered
    )

    preprocessor = make_preprocessor(engineered)

    # Fit only on training data.
    train_processed = preprocessor.fit_transform(X_train)
    test_processed = preprocessor.transform(X_test)

    assert np.isfinite(train_processed).all()
    assert np.isfinite(test_processed).all()

    assert len(test_processed) == len(test_raw)

    model = LogisticRegression(
        max_iter=1000, random_state=SEED
    )

    model.fit(train_processed, y_train)

    predictions = model.predict(test_processed)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    results.append({
        "configuration": name,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "processed_features": train_processed.shape[1],
        "accuracy": accuracy,
        "f1": f1
    })

    joblib.dump(
        model, OUT / f"{name}_model.joblib"
    )

    filename = (
        "preprocessor.joblib" if engineered
        else "baseline_preprocessor.joblib"
    )

    joblib.dump(
        preprocessor, OUT / filename
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1: {f1:.4f}")

    if engineered:

        # Store transformed train/test rows with split and label.
        # Large datasets remain in the ignored root data directory.
        names = [
            f"feature_{i}"
            for i in range(train_processed.shape[1])
        ]

        a = pd.DataFrame(train_processed, columns=names)
        b = pd.DataFrame(test_processed, columns=names)

        a.insert(0, "source_row", train_raw.index)
        b.insert(0, "source_row", test_raw.index)

        a.insert(0, "split", "train")
        b.insert(0, "split", "test")

        a["income"] = y_train.to_numpy()
        b["income"] = y_test.to_numpy()

        pd.concat(
            [a, b], ignore_index=True
        ).to_csv(
            processed_path,
            index=False,
            float_format="%.12g",
            lineterminator="\n"
        )

        clipper = (
            preprocessor.named_transformers_["numeric"]
            .named_steps["clip"]
        )

        pd.DataFrame({
            "feature": NUMERIC + [
                "capital_net", "hours_per_age"
            ],
            "train_percentile_1": clipper.lower_,
            "train_percentile_99": clipper.upper_
        }).to_csv(
            OUT / "clipping_thresholds.csv",
            index=False
        )


results_df = pd.DataFrame(results)

results_df.to_csv(
    OUT / "model_comparison.csv",
    index=False,
    float_format="%.6f"
)


# SHA256 fingerprint of the processed dataset.
hasher = hashlib.sha256()

with processed_path.open("rb") as f:
    for block in iter(lambda: f.read(1024 * 1024), b""):
        hasher.update(block)

digest = hasher.hexdigest()

(OUT / "processed_sha256.txt").write_text(
    digest + "\n", encoding="utf-8"
)

config = {
    "dataset": "adult",
    "openml_id": 1590,
    "actual_source": dataset_source,
    "version": 2,
    "seed": SEED,
    "test_size": 0.30,
    "stratified": True,
    "numeric_imputation": "median",
    "categorical_imputation": "most_frequent",
    "clip_percentiles": [1, 99],
    "fit_on": "train_only",
    "duplicates_removed_from": "train_only",
    "numeric_scaling": "StandardScaler",
    "categorical_encoding": "OneHotEncoder",
    "derived_features": {
        "capital_net": "capital-gain - capital-loss",
        "hours_per_age": "hours-per-week / (age - 16)"
    },
    "processed_dataset": "data/adult/processed_dataset.csv",
    "processed_sha256": digest
}

(LAB / "config.yaml").write_text(
    yaml.safe_dump(config, sort_keys=False),
    encoding="utf-8"
)


# Data card
data_card = f"""# Data Card: UCI Adult Census Income

## Source

UCI Machine Learning Repository, Adult dataset.
Extracted from the 1994 US Census database.

Original source:
https://archive.ics.uci.edu/dataset/2/adult

OpenML dataset 1590, version 2:
https://www.openml.org/d/1590

Actual ingestion source: {dataset_source}.

## License

The UCI repository lists the dataset under CC BY 4.0.
https://creativecommons.org/licenses/by/4.0/

## Size and Structure

- Original records: {len(raw)}
- Input features: 14
- Target: annual income above or at/below USD 50,000.
- Original columns including target: 15
- Training records before duplicate removal: {train_before}
- Training records after duplicate removal: {len(train_raw)}
- Test records: {len(test_raw)}

## Missing Values

Question marks and missing values are treated as unknown.
Imputation statistics are fitted exclusively on training data.

{pd.Series(missing_counts).to_string()}

## Known Biases

The dataset represents historical US census records.
It may reflect historical income inequality and demographic
imbalances. Race, sex, occupation and other features can
introduce discriminatory correlations. It is not representative
of current global income distributions.

## Privacy and Ethical Concerns

The dataset contains demographic and socioeconomic attributes.
Combinations of these attributes can create re-identification
risks. Predictions should not be used as the sole basis for
employment, lending or other consequential decisions.

## Label Quality

Conflicting duplicate-feature groups: {conflict_groups}.

Records belonging to conflicting groups: {conflict_rows}.

A reproducible 50-row sample is provided for manual review.
Automated checks do not replace human label-quality inspection.

## Reproducibility

Seed: 42.

Processed dataset SHA256:

{digest}

Configuration: config.yaml.
"""

(LAB / "data_card.md").write_text(
    data_card, encoding="utf-8"
)


def markdown_table(df):

    lines = [
        "| " + " | ".join(df.columns) + " |",
        "| " + " | ".join(
            ["---"] * len(df.columns)
        ) + " |"
    ]

    for row in df.itertuples(index=False, name=None):
        lines.append(
            "| " + " | ".join(
                f"{v:.6f}" if isinstance(v, float)
                else str(v) for v in row
            ) + " |"
        )

    return "\n".join(lines)


base = results_df.iloc[0]
engineered = results_df.iloc[1]

automatic_findings = (
    review_df["automatic_findings"] != "None"
).sum()

report = f"""# Lab 04: Data Pipeline and Quality

## Goal and Problem Definition

The objective is to predict whether annual income exceeds
USD 50,000 using fourteen census attributes. The task is
binary classification. The input combines numerical and
categorical variables, including education, occupation,
working hours and demographic characteristics.

Accuracy measures the proportion of correct predictions.
F1 measures the balance between precision and recall for
the higher-income class. Both metrics are necessary
because the classes are not equally represented.

The pipeline must be reproducible and prevent data leakage.
The test dataset must not influence imputation, clipping,
scaling, category encoding or model training. Data quality
issues must be reported rather than silently discarded.
Historical demographic biases also limit the appropriate
real-world use of the resulting classifier.

## Ingestion

Source: {dataset_source}.

Raw shape: {raw.shape[0]} rows and {raw.shape[1]} columns.

The original values were saved before cleaning.

## Schema Validation

{markdown_table(pd.read_csv(OUT / "schema_summary.csv"))}

The complete range, category, type, duplicate and missing
value checks are recorded in results/validation_report.csv.

## Cleaning and Transformation

- Stratified 70/30 split, random state 42.
- Initial training records: {train_before}.
- Exact training duplicates removed: {removed_duplicates}.
- Final training records: {len(train_raw)}.
- Test records retained: {len(test_raw)}.
- Numeric missing values: training median.
- Categorical missing values: training mode.
- Numeric clipping: training first and 99th percentiles.
- Numeric features standardized after clipping.
- Categorical features one-hot encoded.
- Unseen test categories ignored by the encoder.

All preprocessing statistics were fitted on training data.
The test set was transformed without removing records.

## Feature Engineering

capital_net = capital-gain - capital-loss

hours_per_age = hours-per-week / (age - 16)

Two Logistic Regression models were fitted to compare
the original features against the engineered features.

## Results

{markdown_table(results_df)}

## Label Quality Audit

Conflicting duplicate-feature groups: {conflict_groups}.

Rows in those groups: {conflict_rows}.

Fifty records were selected using random state 42.
Automated checks found {automatic_findings} sampled
records with possible impossible or inconsistent values.

The sample is stored in results/audit_sample_50.csv.
Automated findings and manual review status are stored
in results/audit_review_50.csv.

Manual inspection status: PENDING.

## Reproducibility

The processed dataset is stored under data/adult/.

SHA256: {digest}

The configuration and hash are recorded in config.yaml
and results/processed_sha256.txt.

Run from repository root:

    .venv/Scripts/python.exe lab04/src/run_lab04.py

The fitted feature-engineering preprocessor is saved
as results/preprocessor.joblib.

## Conclusions

1. Train-only imputation, clipping, scaling and encoding
   prevent the test dataset from influencing fitted
   preprocessing statistics. All test rows were preserved.

2. Accuracy changed from {base["accuracy"]:.4f} to
   {engineered["accuracy"]:.4f} after feature engineering.
   F1 changed from {base["f1"]:.4f} to
   {engineered["f1"]:.4f}. Derived features should be
   assessed using measured performance rather than
   assuming that additional features improve a model.

3. The audit identified {conflict_groups} conflicting
   feature groups containing {conflict_rows} records.
   Label quality and historical demographic biases
   must be considered when interpreting model results.

## Environment

See results/versions.txt. The Python and PyArrow
deviations documented in Lab 01 also apply.
"""

(LAB / "report.md").write_text(
    report, encoding="utf-8"
)

print("\n=== SCHEMA SUMMARY ===")
print(pd.read_csv(OUT / "schema_summary.csv").to_string(index=False))

print("\n=== MODEL COMPARISON ===")
print(results_df.to_string(index=False))

print("\n=== DATA QUALITY ===")
print(f"Raw rows: {len(raw)}")
print(f"Raw columns: {len(raw.columns)}")
print(f"Training duplicates removed: {removed_duplicates}")
print(f"Test rows preserved: {len(test_raw)}")
print(f"Conflicting groups: {conflict_groups}")
print(f"Conflicting rows: {conflict_rows}")
print(f"Automated findings in sample: {automatic_findings}")

print("\n=== SHA256 ===")
print(digest)

print("\n=== LAB 04 AUTOMATED TASKS COMPLETED ===")
print("Manual review of 50 rows remains required.")
