# spam_classifier_app.py
import re
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ---------------------------
# Streamlit Config
# ---------------------------
st.set_page_config(page_title="Phishing Defender AI", page_icon="🛡️", layout="wide")

# ---------------------------
# Train Model at Runtime (No PKL files)
# ---------------------------
@st.cache_resource
def train_spam_model():
    # Load dataset
    df = pd.read_csv(
        "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
        sep="\t", header=None, names=["label", "message"]
    )
    df["label_num"] = df.label.map({"ham": 0, "spam": 1})

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label_num"], test_size=0.2, random_state=42
    )

    # Vectorize
    vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train model
    model = LogisticRegression()
    model.fit(X_train_vec, y_train)

    # Accuracy (printed in logs)
    acc = accuracy_score(y_test, model.predict(X_test_vec))
    print(f"Spam model trained with accuracy: {acc:.2f}")

    return model, vectorizer

model, vectorizer = train_spam_model()

# ---------------------------
# URL Detector (Regex)
# ---------------------------
def is_suspicious_url(url):
    suspicious_patterns = [
        r"(http|https):\/\/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}",
        r"(http|https):\/\/.*\.(ru|cn|tk|xyz|top)",
        r"(http|https):\/\/.*(@|%40)",
        r"(http|https):\/\/.*([0-9]{5,})",
        r"(http|https):\/\/.*(free|login|verify|update|secure|prize|bonus).*"
    ]
    for pattern in suspicious_patterns:
        if re.search(pattern, url.lower()):
            return True
    return False

# ---------------------------
# Styling
# ---------------------------
st.markdown("""
    <style>
        .stApp {
            background: radial-gradient(circle at 15% 20%, rgba(255,0,128,0.3), transparent 40%),
                        radial-gradient(circle at 80% 30%, rgba(0,200,255,0.25), transparent 40%),
                        radial-gradient(circle at 40% 80%, rgba(0,255,128,0.25), transparent 40%),
                        #0f0f0f;
            background-attachment: fixed;
            color: white;
        }
        .title {
            font-size: 3rem !important;
            font-weight: bold;
            color: white;
            text-align: center;
            margin-top: 10px;
        }
        .subtitle {
            font-size: 1.2rem;
            color: #e2e8f0;
            text-align: center;
            margin-bottom: 40px;
        }
        .card {
            background: rgba(255, 255, 255, 0.08);
            backdrop-filter: blur(12px);
            padding: 25px;
            border-radius: 20px;
            box-shadow: 0 8px 25px rgba(0,0,0,0.6);
        }
        textarea, input {
            background: rgba(30, 41, 59, 0.8) !important;
            color: white !important;
            border-radius: 12px !important;
            border: 1px solid rgba(255,255,255,0.2) !important;
        }
        .stButton>button {
            background: linear-gradient(90deg, #ec4899, #8b5cf6);
            color: white;
            border-radius: 12px;
            padding: 12px 24px;
            font-weight: bold;
            transition: all 0.3s ease;
            border: none;
        }
        .stButton>button:hover {
            transform: scale(1.05);
            background: linear-gradient(90deg, #8b5cf6, #ec4899);
            box-shadow: 0 4px 15px rgba(236, 72, 153, 0.6);
        }
    </style>
""", unsafe_allow_html=True)

# ---------------------------
# UI
# ---------------------------
st.markdown("<div class='title'>🛡️ Phishing Defender AI</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Analyze suspicious URLs or emails instantly with AI.</div>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🌐 Check a URL")
    url_input = st.text_area("Paste website URL here (e.g., example.com or https://...)", height=100)
    if st.button("Analyze URL"):
        if url_input.strip() == "":
            st.warning("⚠️ Please enter a URL before checking.")
        else:
            if is_suspicious_url(url_input):
                st.error("🚨 This URL looks **Suspicious / Harmful**")
            else:
                st.success("✅ This URL looks **Safe**")
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📧 Check Email Content")
    user_input = st.text_area("Paste email content here...", height=150)
    if st.button("Analyze Content"):
        if user_input.strip() == "":
            st.warning("⚠️ Please enter some text before classification.")
        else:
            user_vec = vectorizer.transform([user_input])
            prediction = model.predict(user_vec)[0]
            prediction_prob = model.predict_proba(user_vec)[0]

            ham_confidence = prediction_prob[0] * 100
            spam_confidence = prediction_prob[1] * 100

            if prediction == 0 and ham_confidence > 80:
                st.success(f"✅ Not Spam (Confidence: {ham_confidence:.2f}%)")
            else:
                st.error(f"🚨 Spam / Phishing (Confidence: {spam_confidence:.2f}%)")
    st.markdown("</div>", unsafe_allow_html=True)
