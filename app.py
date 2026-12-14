"""Optional interactive prediction app. Run: streamlit run app.py"""
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Real AI Product", page_icon="🤖")
st.title("From Raw Data to a Real AI Product")
st.caption("Five educational Machine Learning examples · by Yamil Emmanuel Fajouri")
projects = {
    "SMS Spam Detector": "01_sms_spam", "Car Price Estimator": "02_car_prices",
    "Customer Churn": "03_customer_churn", "Exam Scores": "04_exam_scores",
    "Hotel Cancellations": "05_hotel_cancellations",
}
name = st.selectbox("Project", list(projects))
output = Path("outputs") / projects[name]
if not (output / "model.joblib").exists():
    st.info("Train this project first. See the project README for instructions.")
    st.stop()
metadata = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
# ONLY load your own trusted, locally generated Joblib model.
model = joblib.load(output / "model.joblib")
st.write("Model:", metadata["model"])
with st.form("prediction"):
    if metadata["text_column"]:
        value = st.text_area("SMS message", "Congratulations! You won a prize!")
        candidate = pd.Series([value], name=metadata["text_column"])
    else:
        values = {}
        for feature in metadata["numerical"]:
            values[feature] = st.number_input(feature, value=float(metadata["numeric_defaults"][feature]))
        for feature in metadata["categorical"]:
            values[feature] = st.selectbox(feature, metadata["category_options"][feature])
        candidate = pd.DataFrame([values])
    submitted = st.form_submit_button("Predict")
if submitted:
    prediction = model.predict(candidate)[0]
    if metadata["task"] == "classification":
        label = "Spam" if projects[name] == "01_sms_spam" and prediction == 1 else (
            "Not spam" if projects[name] == "01_sms_spam" else ("Yes" if prediction == 1 else "No"))
        st.success(f"Prediction: {label}")
    else:
        st.success(f"Predicted value: {float(prediction):,.2f}")
    st.caption("Educational demo only — predictions can be wrong.")
