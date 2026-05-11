# AI Resume Screener — Model Training Notebook
# ================================================
# This file is meant to be opened in Jupyter Notebook / VS Code.
# Run each cell in order.

# ── Cell 1: Imports ──────────────────────────────────────────────
import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
import joblib
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report,
                             accuracy_score,
                             confusion_matrix,
                             ConfusionMatrixDisplay)

nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))
print("Imports OK ✅")

# ── Cell 2: Load Data ────────────────────────────────────────────
DATASET_PATH = os.path.join("..", "dataset", "UpdatedResumeDataSet.csv")
df = pd.read_csv(DATASET_PATH)
print(f"Shape: {df.shape}")
df.head()

# ── Cell 3: EDA ──────────────────────────────────────────────────
plt.figure(figsize=(14, 6))
df["Category"].value_counts().plot(kind="bar", color="mediumpurple", edgecolor="white")
plt.title("Resume Category Distribution", fontsize=14)
plt.xlabel("Category")
plt.ylabel("Count")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# ── Cell 4: Text Cleaning ────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(w for w in text.split() if w not in STOP_WORDS)

df["cleaned"] = df["Resume"].apply(clean_text)
print("Sample cleaned text:")
print(df["cleaned"].iloc[0][:300])

# ── Cell 5: Train / Test Split ───────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    df["cleaned"], df["Category"],
    test_size=0.2, random_state=42, stratify=df["Category"]
)
print(f"Train: {len(X_train)}  |  Test: {len(X_test)}")

# ── Cell 6: TF-IDF Vectorisation ─────────────────────────────────
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf  = vectorizer.transform(X_test)
print(f"Feature matrix shape: {X_train_tfidf.shape}")

# ── Cell 7: Model Training ───────────────────────────────────────
model = LogisticRegression(max_iter=1000, C=5, solver="lbfgs", multi_class="auto")
model.fit(X_train_tfidf, y_train)
print("Model trained ✅")

# ── Cell 8: Evaluation ───────────────────────────────────────────
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc * 100:.2f}%\n")
print(classification_report(y_test, y_pred))

# ── Cell 9: Confusion Matrix ─────────────────────────────────────
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
fig, ax = plt.subplots(figsize=(14, 12))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
disp.plot(ax=ax, colorbar=False, xticks_rotation=45)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# ── Cell 10: Save Model & Vectorizer ─────────────────────────────
MODEL_PATH      = os.path.join("..", "model.pkl")
VECTORIZER_PATH = os.path.join("..", "vectorizer.pkl")

joblib.dump(model, MODEL_PATH)
joblib.dump(vectorizer, VECTORIZER_PATH)
print(f"Saved → {MODEL_PATH}")
print(f"Saved → {VECTORIZER_PATH}")
