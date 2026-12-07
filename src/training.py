from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import (
    DEFAULT_DATA_PATH,
    build_preprocessor,
    load_dataset,
    split_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "used_car_model.pkl"


def build_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced",
        ),
    }


def train_models(X_train, y_train):
    trained_models = {}
    for name, estimator in build_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline
    return trained_models


def train_and_select(data_path: str | Path = DEFAULT_DATA_PATH):
    data = load_dataset(data_path)
    X_train, X_test, y_train, y_test = split_data(data)
    models = train_models(X_train, y_train)
    return models, X_test, y_test


def save_model(model, path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    model_path = Path(path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return model_path


def main() -> None:
    from sklearn.metrics import f1_score

    models, X_test, y_test = train_and_select()
    scores = {
        name: f1_score(y_test, model.predict(X_test), average="macro", zero_division=0)
        for name, model in models.items()
    }
    best_name = max(scores, key=scores.get)
    model_path = save_model(models[best_name])
    print(f"Selected model: {best_name} (macro-F1: {scores[best_name]:.3f})")
    print(f"Saved model: {model_path}")


if __name__ == "__main__":
    main()
