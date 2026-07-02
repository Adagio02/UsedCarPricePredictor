print("train_model.py is running")

import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

print("Script started...")

def clean_data(df):
    df = df.copy()

    columns_to_keep = [
        "price",
        "year",
        "manufacturer",
        "model",
        "condition",
        "cylinders",
        "fuel",
        "odometer",
        "title_status",
        "transmission",
        "drive",
        "type",
        "paint_color",
        "state"
    ]

    df = df[columns_to_keep]

    df = df.dropna(subset=["price", "year", "odometer"])

    df = df[(df["price"] > 1000) & (df["price"] < 100000)]
    df = df[(df["year"] >= 1990) & (df["year"] <= 2025)]
    df = df[(df["odometer"] >= 0) & (df["odometer"] < 300000)]

    categorical_cols = df.select_dtypes(include="object").columns
    df[categorical_cols] = df[categorical_cols].fillna("Unknown")

    df = df.drop_duplicates()

    return df


df = pd.read_csv("Data/vehicles.csv")
df = clean_data(df)

print("Starting model training...")

print("Loaded data:", df.shape)

# Use sample first so training does not run forever
df = df.sample(n=min(30000, len(df)), random_state=42)

target = "price"

features = [
    "year",
    "manufacturer",
    "model",
    "condition",
    "cylinders",
    "fuel",
    "odometer",
    "title_status",
    "transmission",
    "drive",
    "type",
    "paint_color",
    "state"
]

X = df[features]
y = df[target]

numeric_features = ["year", "odometer"]

categorical_features = [
    "manufacturer",
    "model",
    "condition",
    "cylinders",
    "fuel",
    "title_status",
    "transmission",
    "drive",
    "type",
    "paint_color",
    "state"
]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

model = Ridge(alpha=1.0)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MSE:", mse)
print("R2:", r2)

os.makedirs("Models", exist_ok=True)

joblib.dump(pipeline, "Models/used_car_price_model.pkl")

print("Model saved to Models/used_car_price_model.pkl")