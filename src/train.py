"""Train and compare hate speech classifiers on the Davidson et al. (2017) tweets.

Usage:  python src/train.py
Writes: models/hate_speech_pipeline.joblib, results/metrics.json,
        results/confusion_matrix.png, results/model_comparison.csv
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from preprocess import clean_tweet

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["Hate speech", "Offensive", "Neither"]  # class ids 0, 1, 2 in the dataset
SEED = 42


def features():
    """Word 1-2 grams plus character 2-5 grams (catches misspellings like 'f*ggot')."""
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000,
                                 sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                                 max_features=100000, sublinear_tf=True)),
    ])


CANDIDATES = {
    "Complement Naive Bayes": ComplementNB(alpha=0.3),
    "Logistic Regression (balanced)": LogisticRegression(
        C=4.0, class_weight="balanced", max_iter=3000),
    "Linear SVM (balanced)": LinearSVC(C=0.5, class_weight="balanced"),
}


def main():
    df = pd.read_csv(ROOT / "data" / "labeled_data.csv")
    df["clean"] = df["tweet"].map(clean_tweet)
    print(f"{len(df):,} tweets. Class share:")
    print(df["class"].map(dict(enumerate(LABELS))).value_counts(normalize=True).round(3))

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["class"], test_size=0.2, stratify=df["class"], random_state=SEED)

    rows, best = [], None
    for name, clf in CANDIDATES.items():
        pipe = Pipeline([("features", features()), ("clf", clf)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        row = {
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "macro_f1": f1_score(y_test, pred, average="macro"),
            "hate_f1": f1_score(y_test, pred, labels=[0], average="macro"),
        }
        rows.append(row)
        print(f"{name:32s} acc={row['accuracy']:.3f}  macro-F1={row['macro_f1']:.3f}  "
              f"hate-F1={row['hate_f1']:.3f}")
        # Pick by macro F1: accuracy alone rewards ignoring the small hate class.
        if best is None or row["macro_f1"] > best[1]["macro_f1"]:
            best = (pipe, row, pred)

    pipe, row, pred = best
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(ROOT / "results" / "model_comparison.csv", index=False)

    report = classification_report(y_test, pred, target_names=LABELS, output_dict=True)
    with open(ROOT / "results" / "metrics.json", "w") as f:
        json.dump({"best_model": row["model"], "test_size": int(len(y_test)),
                   "report": report}, f, indent=2)
    print("\nBest:", row["model"])
    print(classification_report(y_test, pred, target_names=LABELS, digits=3))

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=LABELS,
                                            normalize="true", values_format=".2f",
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{row['model']}\nrows = true class, share of each row")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "confusion_matrix.png", dpi=150)

    joblib.dump({"pipeline": pipe, "labels": LABELS},
                ROOT / "models" / "hate_speech_pipeline.joblib", compress=3)
    print("Saved models/hate_speech_pipeline.joblib")


if __name__ == "__main__":
    main()
