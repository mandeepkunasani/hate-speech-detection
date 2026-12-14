"""Classify text with the trained model.

Usage:
  python src/predict.py "your text here" ["another text" ...]
  python src/predict.py            # interactive mode
"""
import sys
from pathlib import Path

import joblib

from preprocess import clean_tweet

MODEL = Path(__file__).resolve().parent.parent / "models" / "hate_speech_pipeline.joblib"


def load():
    if not MODEL.exists():
        sys.exit("No trained model yet. Run:  python src/train.py")
    return joblib.load(MODEL)


def classify(bundle, text: str) -> str:
    label_id = bundle["pipeline"].predict([clean_tweet(text)])[0]
    return bundle["labels"][label_id]


def main():
    bundle = load()
    texts = sys.argv[1:]
    if texts:
        for t in texts:
            print(f"{classify(bundle, t):12s} | {t}")
        return
    print("Type a sentence (empty line to quit).")
    while (t := input("> ").strip()):
        print("  ->", classify(bundle, t))


if __name__ == "__main__":
    main()
