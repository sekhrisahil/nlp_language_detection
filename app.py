import os
from pathlib import Path
import pandas as pd
import joblib
import streamlit as st

from utils.preprocess import clean_text

st.set_page_config(page_title="Language Detection NLP", layout="wide")
st.title("🌍 Language Detection (NLP Project)")
st.write("This app uses **TF-IDF character n-grams + LinearSVC** trained on your CSV dataset.")

MODEL_PATH = Path("models/language_model.joblib")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

model = load_model()

with st.sidebar:
    st.header("⚙️ Setup")
    st.write("1) Train the model first (once):")
    st.code("python train.py", language="bash")
    st.write("2) Then run the app:")
    st.code("streamlit run app.py", language="bash")
    st.divider()
    st.write(f"Model status: {'✅ Found' if MODEL_PATH.exists() else '❌ Not found'}")
    if not MODEL_PATH.exists():
        st.info("Train the model to generate models/language_model.joblib")

tab1, tab2 = st.tabs(["🔎 Single Text Prediction", "📄 Batch Predict on CSV"])

with tab1:
    st.subheader("Single Text Prediction")
    text = st.text_area("Enter text:", height=160, placeholder="Type or paste any text (any language)...")
    if st.button("Predict Language", type="primary"):
        if model is None:
            st.error("Model not found. Please train first: `python train.py`")
        elif not text.strip():
            st.warning("Please enter text.")
        else:
            cleaned = clean_text(text)
            pred = model.predict([cleaned])[0]
            st.success(f"Predicted Language: **{pred}**")

with tab2:
    st.subheader("Batch Prediction (Upload a CSV)")
    st.write("Upload a CSV with a **Text** column (same as your dataset). The app will add a **predicted_language** column and let you download the results.")
    up = st.file_uploader("Upload CSV", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        if "Text" not in df.columns:
            st.error("CSV must contain a 'Text' column.")
        else:
            if model is None:
                st.error("Model not found. Please train first: `python train.py`")
            else:
                df["Text_clean"] = df["Text"].astype(str).map(clean_text)
                df["predicted_language"] = model.predict(df["Text_clean"].tolist())
                st.dataframe(df.head(20), use_container_width=True)

                out_csv = df.drop(columns=["Text_clean"]).to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Predictions CSV",
                    data=out_csv,
                    file_name="language_predictions.csv",
                    mime="text/csv"
                )
