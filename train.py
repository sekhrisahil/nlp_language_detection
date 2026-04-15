import argparse
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score

from utils.preprocess import clean_text

def main():
    parser = argparse.ArgumentParser(description="Train a Language Detection model (TF-IDF + LinearSVC).")
    parser.add_argument("--data", type=str, default="data/language.csv", help="Path to CSV with columns: Text, language")
    parser.add_argument("--model_out", type=str, default="models/language_model.joblib", help="Output model path")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test split ratio")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    data_path = Path(args.data)
    df = pd.read_csv(data_path)

    if "Text" not in df.columns or "language" not in df.columns:
        raise ValueError("CSV must contain columns named 'Text' and 'language'.")

    df["Text"] = df["Text"].astype(str).map(clean_text)
    df = df[df["Text"].str.len() > 0].copy()

    X = df["Text"].values
    y = df["language"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),   # character ngrams work great for language ID
            lowercase=False
        )),
        ("clf", LinearSVC())
    ])

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Test Accuracy: {acc:.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, preds))

    out_path = Path(args.model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)
    print(f"\nSaved model to: {out_path}")

if __name__ == "__main__":
    main()
