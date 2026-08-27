from functools import lru_cache

import joblib
import pandas as pd

from train_model import ARTIFACT_PATH, clean_text, train_and_save


@lru_cache(maxsize=1)
def load_bundle():
    if not ARTIFACT_PATH.exists():
        train_and_save()
    return joblib.load(ARTIFACT_PATH)


def _features(title, text):
    bundle = load_bundle()
    content = clean_text(f"{title or ''} {text or ''}")
    return bundle, bundle["vectorizer"].transform([content])


def predict_news(title, text=""):
    bundle, features = _features(title, text)
    model_name = bundle["best_model_name"]
    prediction = int(bundle["models"][model_name].predict(features)[0])
    return {
        "model": model_name,
        "f1_score": bundle["scores"][model_name],
        "prediction": prediction,
        "label": "True" if prediction else "Fake",
    }


def predict_by_vote(title, text=""):
    bundle, features = _features(title, text)
    predictions = {
        name: int(model.predict(features)[0])
        for name, model in bundle["models"].items()
    }
    true_score = sum(predictions.values())
    decision = "True" if true_score >= 3 else "Fake" if true_score <= 1 else "Uncertain"
    return {"predictions": predictions, "true_score": true_score, "decision": decision}
