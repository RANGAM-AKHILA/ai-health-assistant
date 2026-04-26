from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI()

# 📁 Correct path handling
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "health_model.pkl"))
columns = joblib.load(os.path.join(BASE_DIR, "columns.pkl"))

# Input schema
class SymptomInput(BaseModel):
    symptoms: list

@app.get("/")
def home():
    return {"message": "Backend running"}

@app.post("/predict/")
def predict(data: SymptomInput):

    # Create input vector
    input_data = [0] * len(columns)

    for symptom in data.symptoms:
        if symptom in columns:
            index = columns.index(symptom)
            input_data[index] = 1

    input_array = np.array([input_data])

    # 🔥 Prediction probabilities
    probs = model.predict_proba(input_array)[0]

    # Top 3
    top_indices = probs.argsort()[-3:][::-1]

    top_diseases = [model.classes_[i] for i in top_indices]
    top_probs = [float(probs[i]) for i in top_indices]

    return {
        "disease": top_diseases[0],
        "confidence": top_probs[0],
        "top_3": [
            {"disease": top_diseases[i], "confidence": top_probs[i]}
            for i in range(3)
        ],
        "explanation": f"Based on symptoms {data.symptoms}, the predicted disease is {top_diseases[0]}"
    }