import argparse
import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib
import os


def load_data(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def create_features(df):
    df = df.copy()
    df = df.sort_values("date").reset_index(drop=True)
    df["date_ord"] = df["date"].map(lambda d: d.toordinal())
    df["day_of_week"] = df["date"].dt.weekday
    df["month"] = df["date"].dt.month
    # lag features
    df["lag_1"] = df["price"].shift(1)
    df["lag_7"] = df["price"].shift(7)
    # rolling features
    df["roll_7_mean"] = df["price"].rolling(window=7, min_periods=1).mean()
    df["roll_14_mean"] = df["price"].rolling(window=14, min_periods=1).mean()
    # drop rows with NaN introduced by lagging
    df = df.dropna().reset_index(drop=True)
    feature_cols = ["date_ord", "day_of_week", "month", "lag_1", "lag_7", "roll_7_mean", "roll_14_mean"]
    X = df[feature_cols].values
    y = df["price"].values
    return X, y, df


def train_model(X, y, model_type="linear"):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    if model_type == "rf":
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    else:
        model = LinearRegression()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    score = model.score(X_test, y_test)
    mae = mean_absolute_error(y_test, preds)
    return model, score, mae


def predict_next(model, last_date, df, days=1):
    future_date = last_date + timedelta(days=days)
    # build feature row using last known features
    last_row = df.iloc[-1]
    date_ord = future_date.toordinal()
    day_of_week = future_date.weekday()
    month = future_date.month
    lag_1 = float(last_row["price"])
    # for lag_7 and rolling features we reuse last values (approximation)
    lag_7 = float(last_row.get("lag_7", lag_1))
    roll_7 = float(last_row.get("roll_7_mean", lag_1))
    roll_14 = float(last_row.get("roll_14_mean", lag_1))
    x = np.array([[date_ord, day_of_week, month, lag_1, lag_7, roll_7, roll_14]])
    return future_date.date(), float(model.predict(x)[0])


def main(data_path, predict_days, model_type="linear", save_model_path=None):
    df = load_data(data_path)
    X, y, df_feat = create_features(df)
    model, score, mae = train_model(X, y, model_type=model_type)
    last_date = df["date"].max()
    future_date, pred = predict_next(model, last_date, df_feat, predict_days)
    print(f"Model type: {model_type}")
    print(f"Model R^2 score (test): {score:.4f}")
    print(f"Model MAE (test): {mae:.4f}")
    print(f"Predicted gold price for {future_date} (+{predict_days} days): {pred:.2f}")
    if save_model_path:
        os.makedirs(os.path.dirname(save_model_path), exist_ok=True)
        joblib.dump(model, save_model_path)
        print(f"Saved model to {save_model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a simple model and predict gold price")
    parser.add_argument("--data", default="../data/gold_prices.json", help="Path to JSON data")
    parser.add_argument("--predict-days", type=int, default=1, help="Days ahead to predict")
    parser.add_argument("--model-type", choices=["linear", "rf"], default="linear", help="Model type to use")
    parser.add_argument("--save-model", default=None, help="Path to save trained model (joblib)")
    args = parser.parse_args()
    # adjust relative path when running from package root
    data_path = args.data
    if data_path.startswith("../"):
        data_path = data_path.replace("../", "data/")
    main(data_path, args.predict_days, model_type=args.model_type, save_model_path=args.save_model)
