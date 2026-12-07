import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import app
from src.preprocessing import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_preprocessor,
    load_dataset,
    split_data,
)
from src.training import train_models


def make_dataset(rows_per_band=12):
    rows = []
    for label_index, price_band in enumerate(("budget", "mid_range", "premium")):
        for index in range(rows_per_band):
            rows.append(
                {
                    "vehicle_age_years": label_index * 5 + index % 4,
                    "kilometers_driven": 20000 + label_index * 30000 + index * 100,
                    "engine_cc": 1000 + label_index * 500 + index * 10,
                    "owner_type": ("first", "second", "third_or_more")[index % 3],
                    "fuel_type": ("petrol", "diesel")[index % 2],
                    "transmission": ("manual", "automatic")[index % 2],
                    "service_history": ("complete", "partial", "unknown")[index % 3],
                    "price_band": price_band,
                }
            )
    return pd.DataFrame(rows)


def test_load_dataset_drops_duplicates_and_split_is_stratified(tmp_path):
    data = make_dataset()
    data = pd.concat([data, data.iloc[[0]]], ignore_index=True)
    csv_path = tmp_path / "cars.csv"
    data.to_csv(csv_path, index=False)

    loaded = load_dataset(csv_path)
    X_train, X_test, y_train, y_test = split_data(loaded)

    assert len(loaded) == len(data) - 1
    assert list(X_train.columns) == FEATURE_COLUMNS
    assert set(y_train) == set(y_test) == {"budget", "mid_range", "premium"}


def test_preprocessor_accepts_unseen_category():
    data = make_dataset()
    preprocessor = build_preprocessor()
    preprocessor.fit(data[FEATURE_COLUMNS])
    unseen = data[FEATURE_COLUMNS].iloc[[0]].copy()
    unseen.loc[:, "fuel_type"] = "electric"

    transformed = preprocessor.transform(unseen)

    assert transformed.shape[0] == 1


def test_training_produces_predictive_pipelines():
    data = make_dataset()
    X_train, X_test, y_train, _ = split_data(data)

    models = train_models(X_train, y_train)

    assert set(models) == {"Logistic Regression", "Random Forest"}
    for model in models.values():
        predictions = model.predict(X_test)
        assert len(predictions) == len(X_test)
        assert set(predictions).issubset({"budget", "mid_range", "premium"})


def test_predict_endpoint_returns_a_price_band(monkeypatch):
    class MockModel:
        def predict(self, features):
            assert list(features.columns) == NUMERIC_FEATURES + CATEGORICAL_FEATURES
            return np.array(["premium"])

    monkeypatch.setattr(app, "load_model", lambda: MockModel())
    client = TestClient(app.app)

    response = client.post(
        "/predict",
        json={
            "vehicle_age_years": 7,
            "kilometers_driven": 59017,
            "engine_cc": 2200,
            "owner_type": "first",
            "fuel_type": "petrol",
            "transmission": "manual",
            "service_history": "partial",
        },
    )

    assert response.status_code == 200
    assert response.json() == {"predicted_price_band": "premium"}
