"""
train_model.py
──────────────
Trains a TF-IDF + Logistic Regression resume classifier and saves:
  • model.pkl
  • vectorizer.pkl

Usage:
    python train_model.py

Place your dataset CSV (with columns 'Resume' and 'Category')
inside the dataset/ folder and update DATASET_PATH below.
"""

import os
import re
import pandas as pd
import nltk
import joblib
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# ── Config ───────────────────────────────────────────────────────
DATASET_PATH    = os.path.join("dataset", "UpdatedResumeDataSet.csv")
MODEL_PATH      = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"
TEXT_COL        = "Resume"
LABEL_COL       = "Category"

# ── NLTK setup ───────────────────────────────────────────────────
nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOP_WORDS]
    return " ".join(tokens)


def main():
    # 1. Load dataset
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found at '{DATASET_PATH}'.\n"
            "Download from https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset "
            "and place the CSV in the dataset/ folder."
        )

    print(f"[INFO] Loading dataset from {DATASET_PATH} ...")
    df = pd.read_csv(DATASET_PATH)
    print(f"[INFO] Shape: {df.shape}  |  Columns: {list(df.columns)}")

    # 2. Clean text
    print("[INFO] Cleaning resume text ...")
    df["cleaned"] = df[TEXT_COL].apply(clean_text)

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        df["cleaned"], df[LABEL_COL],
        test_size=0.2, random_state=42, stratify=df[LABEL_COL]
    )

    # 4. Vectorize
    print("[INFO] Fitting TF-IDF vectorizer ...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)

    # 5. Train
    print("[INFO] Training Logistic Regression model ...")
    model = LogisticRegression(max_iter=1000, C=5, solver="lbfgs", multi_class="auto")
    model.fit(X_train_tfidf, y_train)

    # 6. Evaluate
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n[RESULT] Accuracy: {acc * 100:.2f}%\n")
    print(classification_report(y_test, y_pred))

    # 7. Save artefacts
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"[INFO] Saved model → {MODEL_PATH}")
    print(f"[INFO] Saved vectorizer → {VECTORIZER_PATH}")


if __name__ == "__main__":
    main()
