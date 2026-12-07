import os

from sklearn.metrics import f1_score

from src.training import DEFAULT_MODEL_PATH, save_model, train_and_select


MIN_MACRO_F1 = float(os.getenv("MIN_MACRO_F1", "0.60"))


def evaluate_and_save(min_macro_f1: float = MIN_MACRO_F1) -> float:
    models, X_test, y_test = train_and_select()
    scores = {
        name: f1_score(
            y_test,
            model.predict(X_test),
            average="macro",
            zero_division=0,
        )
        for name, model in models.items()
    }
    best_name = max(scores, key=scores.get)
    best_score = scores[best_name]
    save_model(models[best_name], DEFAULT_MODEL_PATH)

    print("Model macro-F1 scores:")
    for name, score in scores.items():
        print(f"  {name}: {score:.3f}")
    print(f"Selected model: {best_name} (macro-F1: {best_score:.3f})")
    print(f"Saved selected model to {DEFAULT_MODEL_PATH}")

    if best_score < min_macro_f1:
        raise RuntimeError(
            f"Model macro-F1 {best_score:.3f} is below the required "
            f"threshold {min_macro_f1:.3f}."
        )
    return best_score


if __name__ == "__main__":
    evaluate_and_save()
