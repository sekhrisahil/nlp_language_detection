# 🌍 NLP Project: Language Detection (VS Code)

This project trains a **Language Identification** model using your dataset `data/language.csv` (columns: `Text`, `language`).
Model: **TF-IDF (character n-grams) + LinearSVC**

## ✅ Features
- Train a model from your CSV
- Predict language for a single input text
- Batch predict by uploading a CSV and downloading results

---

## 1) Setup (VS Code Terminal)

### Create venv
```bash
python -m venv .venv
```

Activate:

**Windows**
```bash
.venv\Scripts\activate
```

**Mac/Linux**
```bash
source .venv/bin/activate
```

### Install dependencies
```bash
pip install -r requirements.txt
```

---

## 2) Train the Model
```bash
python train.py
```

This creates:
- `models/language_model.joblib`

---

## 3) Run the Streamlit App
```bash
streamlit run app.py
```

---

## 4) Batch Prediction CSV Format
Your CSV should have a column named:
- `Text`

The app will add:
- `predicted_language`

---

## Notes
- Character n-grams are usually best for language detection.
- You can replace `data/language.csv` with any similar dataset as long as it has `Text` and `language` columns.
