from flask import Flask, request, render_template_string
import joblib
import re
import nltk
import os

# ── Download NLTK data (only first run) ──────────────────────────
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

app = Flask(__name__)

# ── Load model & vectorizer if they exist ────────────────────────
MODEL_PATH      = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"

model      = joblib.load(MODEL_PATH)      if os.path.exists(MODEL_PATH)      else None
vectorizer = joblib.load(VECTORIZER_PATH) if os.path.exists(VECTORIZER_PATH) else None

# ── HTML Template ────────────────────────────────────────────────
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>AI Resume Screener</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Segoe UI', sans-serif;
      background: linear-gradient(135deg, #1a1a2e, #16213e, #0f3460);
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      color: #eee;
    }
    .card {
      background: rgba(255,255,255,0.07);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255,255,255,0.15);
      border-radius: 18px;
      padding: 40px;
      width: 640px;
      box-shadow: 0 20px 50px rgba(0,0,0,0.4);
    }
    h1 { font-size: 1.8rem; margin-bottom: 8px; color: #a78bfa; }
    p.sub { font-size: 0.9rem; color: #94a3b8; margin-bottom: 24px; }
    textarea {
      width: 100%; height: 180px;
      background: rgba(255,255,255,0.08);
      border: 1px solid rgba(255,255,255,0.2);
      border-radius: 10px;
      padding: 12px;
      color: #f1f5f9;
      font-size: 0.95rem;
      resize: vertical;
      outline: none;
    }
    textarea:focus { border-color: #a78bfa; }
    button {
      margin-top: 16px;
      width: 100%;
      padding: 13px;
      background: linear-gradient(90deg, #7c3aed, #4f46e5);
      color: white;
      border: none;
      border-radius: 10px;
      font-size: 1rem;
      cursor: pointer;
      transition: opacity 0.2s;
    }
    button:hover { opacity: 0.88; }
    .result-box {
      margin-top: 24px;
      padding: 18px;
      background: rgba(167,139,250,0.12);
      border: 1px solid #7c3aed;
      border-radius: 10px;
    }
    .result-box h2 { color: #a78bfa; margin-bottom: 6px; }
    .result-box p  { color: #c4b5fd; font-size: 1rem; }
    .warn { color: #f87171; font-size: 0.88rem; margin-top: 12px; }
  </style>
</head>
<body>
  <div class="card">
    <h1>🤖 AI Resume Screener</h1>
    <p class="sub">Paste resume text below to predict the job category.</p>
    <form method="POST" action="/predict">
      <textarea name="resume_text" placeholder="Paste resume content here...">{{ resume_text }}</textarea>
      <button type="submit">Analyse Resume ✨</button>
    </form>

    {% if prediction %}
    <div class="result-box">
      <h2>Predicted Category</h2>
      <p>{{ prediction }}</p>
    </div>
    {% endif %}

    {% if error %}
    <p class="warn">⚠️ {{ error }}</p>
    {% endif %}
  </div>
</body>
</html>
"""

# ── Helper ───────────────────────────────────────────────────────
STOP_WORDS = set(stopwords.words("english"))

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)                 # keep letters only
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOP_WORDS]
    return " ".join(tokens)


# ── Routes ───────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    return render_template_string(HTML_TEMPLATE, prediction=None, error=None, resume_text="")


@app.route("/predict", methods=["POST"])
def predict():
    resume_text = request.form.get("resume_text", "").strip()

    if not resume_text:
        return render_template_string(HTML_TEMPLATE,
                                      prediction=None,
                                      error="Please paste some resume text.",
                                      resume_text="")

    if model is None or vectorizer is None:
        return render_template_string(HTML_TEMPLATE,
                                      prediction=None,
                                      error="Model not found. Please train the model first (see notebooks/).",
                                      resume_text=resume_text)

    cleaned  = clean_text(resume_text)
    features = vectorizer.transform([cleaned])
    category = model.predict(features)[0]

    return render_template_string(HTML_TEMPLATE,
                                  prediction=category,
                                  error=None,
                                  resume_text=resume_text)


if __name__ == "__main__":
    app.run(debug=True)
