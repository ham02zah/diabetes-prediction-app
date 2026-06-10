import os
import json
import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = "models/diabetes_model.joblib"
METRICS_PATH = "reports/metrics.json"


st.set_page_config(
    page_title="Diabetes Prediction App",
    page_icon="🩺",
    layout="centered",
)


st.title("🩺 Diabetes Prediction App")

st.write(
    "Enter patient medical details below. "
    "The machine learning model will predict whether the patient is likely to have diabetes."
)


@st.cache_resource
def load_model():
    """Load trained diabetes prediction model."""
    if not os.path.exists(MODEL_PATH):
        return None

    return joblib.load(MODEL_PATH)


def load_metrics():
    """Load saved model evaluation metrics."""
    if not os.path.exists(METRICS_PATH):
        return None

    with open(METRICS_PATH, "r") as file:
        return json.load(file)


model = load_model()
metrics = load_metrics()

if model is None:
    st.error(
        "Model not found. Train the model first by running:\n\n"
        "`python3.11 src/train_model.py`"
    )
    st.stop()


st.subheader("Patient Input Details")

pregnancies = st.number_input(
    "Pregnancies",
    min_value=0,
    max_value=20,
    value=1,
)

glucose = st.number_input(
    "Glucose Level",
    min_value=1,
    max_value=250,
    value=120,
)

blood_pressure = st.number_input(
    "Blood Pressure",
    min_value=1,
    max_value=150,
    value=70,
)

skin_thickness = st.number_input(
    "Skin Thickness",
    min_value=1,
    max_value=100,
    value=20,
)

insulin = st.number_input(
    "Insulin",
    min_value=1,
    max_value=900,
    value=80,
)

bmi = st.number_input(
    "BMI",
    min_value=1.0,
    max_value=70.0,
    value=25.0,
)

diabetes_pedigree_function = st.number_input(
    "Diabetes Pedigree Function",
    min_value=0.0,
    max_value=3.0,
    value=0.5,
)

age = st.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=30,
)


if st.button("Predict Diabetes Risk"):
    input_data = pd.DataFrame(
        [
            {
                "Pregnancies": pregnancies,
                "Glucose": glucose,
                "BloodPressure": blood_pressure,
                "SkinThickness": skin_thickness,
                "Insulin": insulin,
                "BMI": bmi,
                "DiabetesPedigreeFunction": diabetes_pedigree_function,
                "Age": age,
            }
        ]
    )

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    no_diabetes_probability = probability[0]
    diabetes_probability = probability[1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("High Diabetes Risk")
        st.write(f"Confidence: {diabetes_probability:.2%}")
    else:
        st.success("Low Diabetes Risk")
        st.write(f"Confidence: {no_diabetes_probability:.2%}")

    st.subheader("Probability Scores")
    st.write(f"No Diabetes: {no_diabetes_probability:.2%}")
    st.write(f"Diabetes: {diabetes_probability:.2%}")

    st.progress(float(diabetes_probability))


st.divider()

st.subheader("Model Evaluation Metrics")

if metrics:
    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    col2.metric("Precision", f"{metrics['precision']:.3f}")
    col3.metric("Recall", f"{metrics['recall']:.3f}")
    col4.metric("F1 Score", f"{metrics['f1_score']:.3f}")
    col5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
else:
    st.info("Metrics file not found. Run training to generate metrics.")


st.divider()

st.subheader("Model Evaluation Visualizations")

graph_paths = {
    "Class Distribution": "visualizations/class_distribution.png",
    "Correlation Heatmap": "visualizations/correlation_heatmap.png",
    "Confusion Matrix": "visualizations/confusion_matrix.png",
    "ROC Curve": "visualizations/roc_curve.png",
    "Model Metrics": "visualizations/model_metrics.png",
}

for title, path in graph_paths.items():
    if os.path.exists(path):
        st.markdown(f"### {title}")
        st.image(path, use_container_width=True)
    else:
        st.warning(f"{title} graph not found. Run training to generate it.")