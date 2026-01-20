import gradio as gr
import pandas as pd
import numpy as np
import pickle


with open("diabetes_rf_pipeline.pkl", "rb") as f:
    model = pickle.load(f)


def predict_diabetes(
    pregnancies,
    glucose,
    blood_pressure,
    skin_thickness,
    insulin,
    bmi,
    diabetes_pedigree,
    age
):
    
    input_data = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": diabetes_pedigree,
        "Age": age,

        
        "glucose_age_interact": glucose * age,
        "bmi_category": np.nan
    }])

    
    prob = model.predict_proba(input_data)[0][1]
    risk_percent = prob * 100

    prediction = (
        "Positive (High Risk)" if prob >= 0.50
        else "Negative (Low Risk)"
    )

    return (
        f"**Prediction:** {prediction}\n\n"
        f"**Diabetes Probability:** {risk_percent:.1f}%"
    )



# Gradio Interface

inputs = [
    gr.Number(label="Pregnancies", value=0, minimum=0),
    gr.Number(label="Glucose (mg/dL)", value=120, minimum=0),
    gr.Number(label="Blood Pressure (mm Hg)", value=70, minimum=0),
    gr.Number(label="Skin Thickness (mm)", value=20, minimum=0),
    gr.Number(label="Insulin (μU/ml)", value=80, minimum=0),
    gr.Number(label="BMI (kg/m²)", value=25.0, minimum=0.0),
    gr.Number(label="Diabetes Pedigree Function", value=0.35, minimum=0.0),
    gr.Number(label="Age (years)", value=30, minimum=0),
]

outputs = gr.Textbox(label="Result")

app = gr.Interface(
    fn=predict_diabetes,
    inputs=inputs,
    outputs=outputs,
    title="Diabetes Risk Predictor (Pima Indians Dataset) Made by Md. Farid Hossen Rehad",
    description=(
        "Enter patient details to estimate diabetes risk.\n\n"
        "Model:Random Forest (Pipeline)"
    ),
    examples=[
        [2, 140, 80, 30, 120, 32.0, 0.45, 38],
        [0, 95, 60, 0, 0, 22.5, 0.25, 25],
        [6, 148, 72, 35, 0, 33.6, 0.627, 50],
    ]
)

if __name__ == "__main__":
    app.launch(share=True)
