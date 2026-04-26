import streamlit as st
import joblib
import requests
import pandas as pd

st.set_page_config(page_title="AI Health Assistant")

st.title("🩺 AI Health Assistant")

# Load symptoms
columns = joblib.load("../backend/columns.pkl")

# Dropdown
selected_symptoms = st.multiselect(
    "Select your symptoms",
    columns
)

if st.button("Analyze"):

    if not selected_symptoms:
        st.warning("⚠️ Please select at least one symptom")

    else:
        st.write("### 🧾 You selected:")

        for symptom in selected_symptoms:
            st.success(f"✔ {symptom}")

        try:
            res = requests.post(
                "http://127.0.0.1:8000/predict/",
                json={"symptoms": selected_symptoms}
            )

            data = res.json()

            # 🧠 Result
            st.write("## 🧠 Prediction Result")
            st.success(f"🦠 Disease: {data['disease']}")

            # 🔢 Confidence
            st.write("### 🔢 Confidence Score")
            st.progress(float(data["confidence"]))

            # 🏆 Top 3
            st.write("### 🏆 Top 3 Predictions")

            for item in data["top_3"]:
                st.write(f"{item['disease']} - {round(item['confidence']*100, 2)}%")

            # 📊 Graph
            st.write("### 📊 Prediction Graph")

            df = pd.DataFrame(data["top_3"])
            df.columns = ["Disease", "Confidence"]

            st.bar_chart(df.set_index("Disease"))

            # 📖 Explanation
            st.write("### 📖 Explanation")
            st.info(data["explanation"])

        except Exception as e:
            st.error(f"❌ Error: {e}")