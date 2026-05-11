# 🤖 AI Resume Screener

An AI-powered resume screening tool that automatically classifies resumes into job categories using Machine Learning (TF-IDF + Logistic Regression).

---

## 📁 Project Structure

```
AI-Resume-Screener/
│
├── app.py                  # Flask web application
├── model.pkl               # Trained ML model (generated after training)
├── vectorizer.pkl          # Fitted TF-IDF vectorizer (generated after training)
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── dataset/                # Place your resume CSV dataset here
├── notebooks/              # Jupyter notebooks for EDA & model training
└── assets/                 # Static files (CSS, images, etc.)
```

---

## 🚀 Setup & Usage

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
Open `notebooks/train_model.ipynb` and run all cells. This will generate `model.pkl` and `vectorizer.pkl`.

### 3. Run the Flask app
```bash
python app.py
```

Then open your browser at `http://127.0.0.1:5000`

---

## 🧠 How It Works

1. **Upload** a resume (plain text, PDF, or DOCX)
2. The text is **cleaned** using NLTK (stopword removal, lowercasing)
3. Text is **vectorized** using TF-IDF
4. A **Logistic Regression** model predicts the job category
5. The **result** is displayed on the web page

---

## 📊 Dataset

Place your dataset CSV file inside the `dataset/` folder.  
Expected columns: `Resume` (text) and `Category` (label).

A popular dataset: [Kaggle - Resume Dataset](https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset)

---

## 🛠️ Tech Stack

- Python 3.10+
- Flask
- scikit-learn
- NLTK
- pandas / numpy
- PyPDF2 / python-docx
