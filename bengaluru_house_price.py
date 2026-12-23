"""
Bengaluru House Price Prediction
--------------------------------
End-to-end workflow:
1. Load the Bengaluru housing CSV
2. Clean column names and common data-quality issues
3. Engineer BHK and total_sqft features
4. Preprocess numeric and categorical columns
5. Train and compare regression models
6. Evaluate on a held-out test set
7. Save the best preprocessing + model pipeline
8. Predict a house price from user input

Expected common dataset columns (the Kaggle Bengaluru_House_Data format):
area_type, availability, location, size, society, total_sqft, bath, balcony, price

Run:
    pip install pandas numpy scikit-learn joblib
    python bengaluru_house_price.py --data bengaluru_house_prices.csv

Optional prediction after training:
    python bengaluru_house_price.py --predict
"""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

MODEL_FILE = "bengaluru_house_price_model.joblib"
TARGET = "price"


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize headers so minor capitalization/spacing differences don't matter."""
    df = df.copy()
    df.columns = [
        re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower())).strip("_")
        for c in df.columns
    ]
    # Common alternate names
    aliases = {
        "bhk": "size",
        "bedrooms": "size",
        "area": "total_sqft",
        "sqft": "total_sqft",
        "price_in_lakhs": "price",
    }
    return df.rename(columns={c: aliases[c] for c in df.columns if c in aliases})


def sqft_to_number(value):
    """Convert values such as '1200', '1200 - 1500', or '1,200 Sq. Ft.' to a number."""
    if pd.isna(value):
        return np.nan
    text = str(value).lower().replace(",", "").strip()
    # Ranges are represented by their midpoint.
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    if not numbers:
        return np.nan
    values = [float(x) for x in numbers[:2]]
    return float(np.mean(values))


def size_to_bhk(value):
    """Extract the bedroom count from values such as '3 BHK' or '2 Bedroom'."""
    if pd.isna(value):
        return np.nan
    match = re.search(r"(\d+(?:\.\d+)?)", str(value))
    return float(match.group(1)) if match else np.nan


def prepare_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = clean_column_names(df)

    if TARGET not in df.columns:
        raise ValueError(
            f"Could not find target column 'price'. Found columns: {list(df.columns)}"
        )

    # Remove exact duplicate rows.
    df = df.drop_duplicates().copy()

    # Convert common numeric columns.
    if "total_sqft" in df.columns:
        df["total_sqft"] = df["total_sqft"].apply(sqft_to_number)
    if "size" in df.columns:
        df["bhk"] = df["size"].apply(size_to_bhk)
        df = df.drop(columns=["size"])
    for col in ["bath", "balcony", "price"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Location is a high-value feature. Fill missing values and combine rare locations.
    if "location" in df.columns:
        df["location"] = df["location"].astype("string").str.strip()
        df["location"] = df["location"].replace({"": pd.NA, "nan": pd.NA})
        df["location"] = df["location"].fillna("unknown").str.lower()

        counts = df["location"].value_counts()
        rare_locations = counts[counts < 10].index
        df.loc[df["location"].isin(rare_locations), "location"] = "other"

    # Remove rows without a usable target.
    df = df.dropna(subset=[TARGET])
    df = df[df[TARGET] > 0]

    # Remove clearly invalid values.
    if "total_sqft" in df.columns:
        df = df[df["total_sqft"].isna() | (df["total_sqft"] > 100)]
    if "bhk" in df.columns:
        df = df[df["bhk"].isna() | ((df["bhk"] >= 1) & (df["bhk"] <= 20))]
    if "bath" in df.columns:
        df = df[df["bath"].isna() | ((df["bath"] >= 1) & (df["bath"] <= 20))]

    # A useful feature for this dataset.
    if "total_sqft" in df.columns and "bhk" in df.columns:
        df["sqft_per_bhk"] = df["total_sqft"] / df["bhk"].replace(0, np.nan)

    # Remove extreme price-per-square-foot outliers using broad, robust bounds.
    if "total_sqft" in df.columns:
        ppsf = df[TARGET] * 100000 / df["total_sqft"]  # price is commonly in lakhs
        valid = ppsf.isna() | ppsf.between(500, 50000)
        df = df[valid]

    # Drop columns that are usually identifiers/free-text or are mostly irrelevant.
    # Keep area_type and availability as categorical features if present.
    drop_cols = [c for c in ["society"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    return df.reset_index(drop=True)


def build_pipeline(X: pd.DataFrame, model):
    categorical = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric),
            ("categorical", categorical_pipe, categorical),
        ],
        remainder="drop",
    )

    return Pipeline(steps=[("preprocessing", preprocess), ("model", model)])


def train_and_evaluate(df: pd.DataFrame):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    if X.empty:
        raise ValueError("No feature columns remain after preprocessing.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    candidates = {
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
    }

    results = []
    fitted = {}

    for name, estimator in candidates.items():
        pipe = build_pipeline(X_train, estimator)
        pipe.fit(X_train, y_train)
        predictions = pipe.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
        fitted[name] = pipe

    results_df = pd.DataFrame(results).sort_values("RMSE")
    print("\nMODEL COMPARISON (price is usually in lakh rupees)")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    best_name = results_df.iloc[0]["Model"]
    best_model = fitted[best_name]

    # Refit the selected model on all available rows before saving.
    best_model.fit(X, y)
    joblib.dump(
        {
            "pipeline": best_model,
            "feature_columns": X.columns.tolist(),
            "target_unit": "lakh rupees (confirm this matches your CSV)",
            "model_name": best_name,
        },
        MODEL_FILE,
    )
    print(f"\nBest model: {best_name}")
    print(f"Saved complete pipeline to: {MODEL_FILE}")
    return best_model, X.columns.tolist()


def predict_interactively():
    saved = joblib.load(MODEL_FILE)
    model = saved["pipeline"]
    feature_columns = saved["feature_columns"]

    print("\nEnter the property details.")
    print("For categorical fields, enter a value similar to those in your CSV.")
    row = {}

    for col in feature_columns:
        if col == "location":
            row[col] = input("Location (e.g. Whitefield): ").strip().lower()
        elif col == "area_type":
            row[col] = input("Area type (e.g. Super built-up Area): ").strip()
        elif col == "availability":
            row[col] = input("Availability (e.g. Ready To Move): ").strip()
        elif col in ("total_sqft", "bhk", "bath", "balcony", "sqft_per_bhk"):
            raw = input(f"{col}: ").strip()
            row[col] = float(raw) if raw else np.nan
        else:
            raw = input(f"{col}: ").strip()
            row[col] = raw if raw else np.nan

    # If sqft_per_bhk is a model feature and wasn't entered, derive it.
    if "sqft_per_bhk" in feature_columns and pd.isna(row.get("sqft_per_bhk")):
        sqft, bhk = row.get("total_sqft"), row.get("bhk")
        if pd.notna(sqft) and pd.notna(bhk) and bhk:
            row["sqft_per_bhk"] = sqft / bhk

    input_df = pd.DataFrame([row], columns=feature_columns)
    predicted_price = float(model.predict(input_df)[0])
    print(f"\nEstimated house price: ₹{predicted_price:,.2f} lakh")
    print(f"Approx. in rupees: ₹{predicted_price * 100000:,.0f}")


def main():
    parser = argparse.ArgumentParser(description="Bengaluru house price prediction")
    parser.add_argument("--data", default="bengaluru_house_prices.csv", help="CSV file path")
    parser.add_argument("--predict", action="store_true", help="Predict using a previously saved model")
    args = parser.parse_args()

    if args.predict:
        if not Path(MODEL_FILE).exists():
            raise FileNotFoundError(
                f"{MODEL_FILE} not found. Train the model first without --predict."
            )
        predict_interactively()
        return

    if not Path(args.data).exists():
        raise FileNotFoundError(
            f"CSV not found: {args.data}\n"
            "Place the CSV beside this script or pass its path with --data."
        )

    print("Loading and preprocessing dataset...")
    df = prepare_dataset(args.data)
    print(f"Rows after cleaning: {len(df):,}")
    print(f"Columns used: {list(df.columns)}")

    train_and_evaluate(df)

    print("\nYou can now run:")
    print("python bengaluru_house_price.py --predict")


if __name__ == "__main__":
    main()
