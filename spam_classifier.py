"""
Spam Email Classifier
---------------------
Trains and compares Naive Bayes and SVM models to classify messages as spam or ham.

Usage:
  python spam_classifier.py                          # train on built-in public dataset (auto-download)
  python spam_classifier.py --data my_data.csv       # your own CSV with columns: label,text
  python spam_classifier.py --predict "You won a free prize, click now!"

Pipeline: text cleaning -> TF-IDF (unigrams + bigrams) -> classifier.
The best model (by F1 on the spam class) is saved to spam_model.joblib.
"""

import argparse
import re
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

DATA_URL = ("https://raw.githubusercontent.com/justmarkham/"
            "pycon-2016-tutorial/master/data/sms.tsv")  # label \t text
MODEL_PATH = "spam_model.joblib"


def clean(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " urltoken ", text)   # keep "has a link" signal
    text = re.sub(r"\d+", " numtoken ", text)                # keep "has numbers" signal
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_data(path: str | None) -> pd.DataFrame:
    if path:
        df = pd.read_csv(path)
        df = df.rename(columns={c: c.lower() for c in df.columns})
        if not {"label", "text"} <= set(df.columns):
            sys.exit("CSV must have columns: label,text")
    else:
        df = pd.read_csv(DATA_URL, sep="\t", header=None, names=["label", "text"])
    df = df.dropna(subset=["label", "text"]).drop_duplicates()
    df["label"] = df["label"].astype(str).str.lower().map(
        {"spam": 1, "ham": 0, "1": 1, "0": 0})
    return df.dropna(subset=["label"]).astype({"label": int})


def make_models():
    vec = lambda: TfidfVectorizer(preprocessor=clean, ngram_range=(1, 2),
                                  min_df=2, sublinear_tf=True)
    return {
        "Naive Bayes": Pipeline([("tfidf", vec()), ("clf", MultinomialNB(alpha=0.1))]),
        "Linear SVM": Pipeline([("tfidf", vec()),
                                ("clf", LinearSVC(C=1.0, class_weight="balanced"))]),
    }


def train(args):
    df = load_data(args.data)
    print(f"Loaded {len(df)} messages | spam: {df.label.sum()} "
          f"({df.label.mean():.1%}) | ham: {(df.label == 0).sum()}\n")

    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=42)

    best_name, best_model, best_f1 = None, None, -1
    for name, model in make_models().items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        f1 = f1_score(y_te, pred)
        print(f"=== {name} ===")
        print(f"Accuracy: {accuracy_score(y_te, pred):.4f} | Spam F1: {f1:.4f}")
        print("Confusion matrix [[TN FP] [FN TP]]:")
        print(confusion_matrix(y_te, pred))
        print(classification_report(y_te, pred, target_names=["ham", "spam"], digits=3))
        if f1 > best_f1:
            best_name, best_model, best_f1 = name, model, f1

    joblib.dump(best_model, MODEL_PATH)
    print(f"Best model: {best_name} (F1 {best_f1:.4f}) -> saved to {MODEL_PATH}")


def predict(text: str):
    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        sys.exit(f"{MODEL_PATH} not found. Train first: python spam_classifier.py")
    label = model.predict([text])[0]
    print("SPAM" if label == 1 else "HAM", "->", text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", help="CSV with columns label,text (label: spam/ham)")
    p.add_argument("--predict", metavar="TEXT", help="classify a message with the saved model")
    args = p.parse_args()
    predict(args.predict) if args.predict else train(args)
