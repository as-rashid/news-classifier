from pathlib import Path
import re
import unicodedata

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
ARTIFACT_PATH = BASE_DIR / "artifacts" / "models.joblib"


def clean_text(value):
    text = "" if pd.isna(value) else str(value)
    for _ in range(2):
        try:
            repaired = text.encode("latin1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            break
        if repaired == text:
            break
        text = repaired
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip().lower()


def load_news_file(path, label):
    frame = pd.read_csv(path, usecols=["title", "text", "subject", "date"])
    frame["title"] = frame["title"].fillna("")
    frame["text"] = frame["text"].fillna("")
    frame["content"] = (frame["title"] + " " + frame["text"]).map(clean_text)
    frame["label"] = label
    return frame[["content", "label"]]


def fit_models(max_features=100_000):
    fake = load_news_file(DATA_DIR / "Fake.csv", 0)
    true = load_news_file(DATA_DIR / "True.csv", 1)
    data = pd.concat([fake, true], ignore_index=True)
    data = data[data["content"].str.len() > 0].drop_duplicates("content")

    train_text, test_text, train_labels, test_labels = train_test_split(
        data["content"],
        data["label"],
        test_size=0.2,
        random_state=42,
        stratify=data["label"],
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        max_features=max_features,
        sublinear_tf=True,
        strip_accents="unicode",
        dtype=np.float32,
    )
    train_features = vectorizer.fit_transform(train_text)
    test_features = vectorizer.transform(test_text)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1_000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(random_state=42),
    }
    scores = {}
    for name, model in models.items():
        model.fit(train_features, train_labels)
        scores[name] = float(f1_score(test_labels, model.predict(test_features)))

    best_model_name = max(scores, key=scores.get)
    return {
        "vectorizer": vectorizer,
        "models": models,
        "scores": scores,
        "best_model_name": best_model_name,
    }


def train_and_save():
    bundle = fit_models()
    ARTIFACT_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, ARTIFACT_PATH, compress=3)
    return ARTIFACT_PATH


if __name__ == "__main__":
    path = train_and_save()
    print(f"Saved model artifacts to {path}")
