# app.py
import streamlit as st
import pickle

# Load model and vectorizer
with open("phishing_email_model.pkl", "rb") as f:
    model, vectorizer = pickle.load(f)

# App Title
st.title("📧 AI-Powered Email Phishing Detector")

st.write("""
Paste any **email content or message** below, and the AI model will analyze it
to detect whether it is **phishing** or **legitimate**.
""")

# User Input
email_text = st.text_area("✉️ Paste Email Content Here:", height=200)

if st.button("🔍 Analyze"):
    if not email_text.strip():
        st.warning("Please paste some email text before analyzing.")
    else:
        # Transform input text
        input_vector = vectorizer.transform([email_text])

        # Predict
        prediction = model.predict(input_vector)[0]
        proba = model.predict_proba(input_vector)[0][prediction]

        # Display result
        st.subheader("🧠 AI Analysis Result:")
        if prediction == 1:
            st.error(f"⚠️ This email is likely **PHISHING** (confidence: {proba*100:.2f}%)")
        else:
            st.success(f"✅ This email looks **LEGITIMATE** (confidence: {proba*100:.2f}%)")

st.caption("Built with ❤️ using Python, scikit-learn, and Streamlit")
