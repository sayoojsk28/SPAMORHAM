import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Page Title
st.title("Spam or Ham Email Checker AI")

# Load Dataset
df = pd.read_csv("emails.csv")

# Input and Output
X = df["text"]
y = df["spam"]

# Convert Text into Numbers
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Train Logistic Regression Model
model = LogisticRegression()
model.fit(X_vectorized, y)

# User Input
email = st.text_area("Enter Email Content")

# Prediction Button
if st.button("Check Email"):

    # Convert User Input
    email_vectorized = vectorizer.transform([email])

    # Predict
    prediction = model.predict(email_vectorized)

    # Display Result
    if prediction[0] == 1:
        st.error("🚨 Spam Email")
    else:
        st.success("✅ Ham Email")