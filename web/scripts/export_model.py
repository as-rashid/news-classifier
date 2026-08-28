"""Fit the classifiers and export them as plain JSON weights.

Netlify Functions run on Node.js, not Python, so the trained scikit-learn
models can't be loaded directly at request time. All four models used here
reduce to something a JS runtime can score cheaply against a sparse TF-IDF
vector: Logistic Regression, Linear SVM and Multinomial Naive Bayes are each
a single dot-product-plus-bias (NB's two class log-likelihoods subtract down
to one linear score), and the Decision Tree is exported as its raw node list
for a straightforward left/right walk.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train_model import fit_models  # noqa: E402

OUTPUT_PATH = (
    Path(__file__).resolve().parent.parent
    / "netlify"
    / "functions"
    / "model"
    / "news-model.json"
)
MAX_FEATURES = 30_000


def linear_export(model):
    return {"weights": model.coef_[0].astype(float).tolist(), "bias": float(model.intercept_[0])}


def naive_bayes_export(model):
    classes = list(model.classes_)
    true_idx, fake_idx = classes.index(1), classes.index(0)
    weights = model.feature_log_prob_[true_idx] - model.feature_log_prob_[fake_idx]
    bias = float(model.class_log_prior_[true_idx] - model.class_log_prior_[fake_idx])
    return {"weights": weights.astype(float).tolist(), "bias": bias}


def tree_export(model):
    tree = model.tree_
    nodes = []
    for i in range(tree.node_count):
        if tree.feature[i] == -2:
            predicted = int(np.argmax(tree.value[i][0]))
            nodes.append({"leaf": True, "class": predicted})
        else:
            nodes.append(
                {
                    "leaf": False,
                    "feature": int(tree.feature[i]),
                    "threshold": float(tree.threshold[i]),
                    "left": int(tree.children_left[i]),
                    "right": int(tree.children_right[i]),
                }
            )
    return {"nodes": nodes}


EXPORTERS = {
    "Logistic Regression": ("linear", linear_export),
    "Linear SVM": ("linear", linear_export),
    "Multinomial Naive Bayes": ("linear", naive_bayes_export),
    "Decision Tree": ("tree", tree_export),
}


def main():
    bundle = fit_models(max_features=MAX_FEATURES)
    vectorizer = bundle["vectorizer"]

    models = {}
    for name, model in bundle["models"].items():
        kind, exporter = EXPORTERS[name]
        models[name] = {"kind": kind, **exporter(model)}

    export = {
        "vocabulary": {term: int(idx) for term, idx in vectorizer.vocabulary_.items()},
        "idf": vectorizer.idf_.astype(float).tolist(),
        "scores": bundle["scores"],
        "bestModel": bundle["best_model_name"],
        "modelOrder": list(bundle["models"].keys()),
        "models": models,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(export, separators=(",", ":")))
    size_mb = OUTPUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUTPUT_PATH} ({size_mb:.2f} MB)")
    print("F1 scores:", bundle["scores"])
    print("Best model:", bundle["best_model_name"])


if __name__ == "__main__":
    main()
