# model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle

# -------------------------------
# STEP 1 — Load dataset
# -------------------------------
df = pd.read_csv("phishing.csv")

# For demonstration, we'll create a fake 'email_content' text column
# by combining multiple columns into one string (simulating text features)
df["email_content"] = df.astype(str).agg(" ".join, axis=1)

# Target label
y = df["CLASS_LABEL"]

# -------------------------------
# STEP 2 — TF-IDF Vectorization
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["email_content"], y, test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2)
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# -------------------------------
# STEP 3 — Train Model
# -------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# -------------------------------
# STEP 4 — Evaluate
# -------------------------------
y_pred = model.predict(X_test_tfidf)
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# -------------------------------
# STEP 5 — Save model + vectorizer
# -------------------------------
with open("phishing_email_model.pkl", "wb") as f:
    pickle.dump((model, vectorizer), f)

print("🎉 Model trained and saved as phishing_email_model.pkl")
