"""
Bengaluru House Price Prediction

Train:
    python bengaluru_house_price.py

Predict after training:
    python bengaluru_house_price.py --predict
"""

import sys
import re
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DATA_FILE = "bengaluru_house_prices.csv"
MODEL_FILE = "bengaluru_house_price_model.joblib"


# Convert area values and use the midpoint when a range is given.
def convert_sqft(value):
    if pd.isna(value):
        return None

    value = str(value).replace(",", "")
    numbers = re.findall(r"\d+\.?\d*", value)

    if len(numbers) == 0:
        return None
    if len(numbers) == 1:
        return float(numbers[0])

    return (float(numbers[0]) + float(numbers[1])) / 2


# Read and clean the housing dataset.
def prepare_data():
    df = pd.read_csv(DATA_FILE)

    df = df.drop_duplicates()

    # Extract BHK from values such as "2 BHK" and "4 Bedroom".
    df["bhk"] = pd.to_numeric(
        df["size"].astype("string").str.extract(r"(\d+)", expand=False),
        errors="coerce"
    )

    df["total_sqft"] = df["total_sqft"].apply(convert_sqft)

    # Convert columns that should contain numbers.
    for column in ["total_sqft", "bath", "balcony", "price"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Clean location values and group locations with very few records.
    df["location"] = df["location"].fillna("unknown").astype(str).str.strip().str.lower()
    location_counts = df["location"].value_counts()
    rare_locations = location_counts[location_counts < 10].index
    df.loc[df["location"].isin(rare_locations), "location"] = "other"

    # Remove rows with invalid house prices and clearly invalid values.
    df = df.dropna(subset=["price"])
    df = df[df["price"] > 0]
    df = df[df["total_sqft"].isna() | (df["total_sqft"] > 100)]
    df = df[df["bhk"].isna() | df["bhk"].between(1, 20)]
    df = df[df["bath"].isna() | df["bath"].between(1, 20)]

    # Create one additional feature.
    df["sqft_per_bhk"] = df["total_sqft"] / df["bhk"]

    # Remove extreme price-per-square-foot values.
    price_per_sqft = df["price"] * 100000 / df["total_sqft"]
    df = df[price_per_sqft.isna() | price_per_sqft.between(500, 50000)]

    # These columns are not used for prediction.
    df = df.drop(columns=["size", "society"])

    return df.reset_index(drop=True)


# Fill missing values and convert categorical columns into numbers.
def prepare_features(X, medians=None, modes=None):
    X = X.copy()

    numeric_columns = X.select_dtypes(include="number").columns
    text_columns = X.select_dtypes(include="object").columns

    if medians is None:
        medians = X[numeric_columns].median().to_dict()
    if modes is None:
        modes = X[text_columns].mode().iloc[0].to_dict()

    for column in numeric_columns:
        X[column] = X[column].fillna(medians[column])

    for column in text_columns:
        X[column] = X[column].fillna(modes[column])

    X = pd.get_dummies(X)
    return X, medians, modes


# Train two models, compare their results, and save the better one.
def train_model(df):
    X = df.drop(columns=["price"])
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    X_train, medians, modes = prepare_features(X_train)
    X_test, _, _ = prepare_features(X_test, medians, modes)

    # Keep the same columns in training and testing data.
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1
        )
    }

    best_model = None
    best_name = ""
    best_rmse = float("inf")

    print("\nMODEL COMPARISON")

    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        r2 = r2_score(y_test, predictions)

        print("\n", name)
        print("MAE :", round(mae, 3))
        print("RMSE:", round(rmse, 3))
        print("R2  :", round(r2, 3))

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_name = name

    # Prepare all records and train the selected model again.
    X_all, medians, modes = prepare_features(X, medians, modes)
    best_model.fit(X_all, y)

    joblib.dump(
        {
            "model": best_model,
            "columns": X_all.columns.tolist(),
            "medians": medians,
            "modes": modes,
            "model_name": best_name
        },
        MODEL_FILE
    )

    print("\nBest model:", best_name)
    print("Model saved as:", MODEL_FILE)


# Use the saved model to estimate a house price.
def predict_price():
    saved = joblib.load(MODEL_FILE)

    house = {
        "area_type": input("Area type: ").strip(),
        "availability": input("Availability: ").strip(),
        "location": input("Location: ").strip().lower(),
        "total_sqft": float(input("Total square feet: ")),
        "bath": float(input("Bathrooms: ")),
        "balcony": float(input("Balconies: ")),
        "bhk": float(input("BHK: "))
    }

    house["sqft_per_bhk"] = house["total_sqft"] / house["bhk"]

    house_df = pd.DataFrame([house])
    house_df, _, _ = prepare_features(
        house_df, saved["medians"], saved["modes"]
    )
    house_df = house_df.reindex(columns=saved["columns"], fill_value=0)

    price = saved["model"].predict(house_df)[0]

    print("\nEstimated house price: Rs.", round(price, 2), "lakh")


# Start training or prediction.
if __name__ == "__main__":
    if "--predict" in sys.argv:
        predict_price()
    else:
        print("Loading and cleaning the dataset...")
        data = prepare_data()
        print("Records after cleaning:", len(data))
        print("Training and comparing models...")
        train_model(data)
