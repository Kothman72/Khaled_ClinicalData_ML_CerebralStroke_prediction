import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_DIR = Path(__file__).parent / "model"

st.set_page_config(page_title="Cerebral stroke risk prediction", page_icon=":material/neurology:")


@st.cache_resource
def load_artifacts():
    pipeline = joblib.load(MODEL_DIR / "stroke_pipeline.joblib")
    metadata = json.loads((MODEL_DIR / "model_metadata.json").read_text())
    return pipeline, metadata


st.title("Cerebral stroke risk prediction")
st.caption("Enter the patient's clinical data to estimate the stroke risk.")

try:
    pipeline, meta = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model files not found in the `model/` folder. "
        "Run the notebook first to train and save the pipeline.",
        title="Model not available",
    )
    st.stop()

cats = meta["categories"]
ranges = meta["numeric_ranges"]
smoking_options = sorted(set(cats["smoking_status"]) | {"unknown"})

with st.form("patient_form"):
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", cats["gender"])
        age = st.number_input(
            "Age (years)", min_value=0.0, max_value=120.0, value=60.0, step=1.0, key="age"
        )
        ever_married = st.selectbox("Ever married", cats["ever_married"])
        work_type = st.selectbox("Work type", cats["work_type"])
        residence = st.selectbox("Residence type", cats["Residence_type"])
    with col2:
        glucose = st.number_input(
            "Average glucose level (mg/dL)",
            min_value=ranges["avg_glucose_level"][0],
            max_value=500.0,
            value=100.0,
        )
        bmi = st.number_input(
            "BMI", min_value=ranges["bmi"][0], max_value=100.0, value=27.0, step=0.1
        )
        smoking = st.selectbox("Smoking status", smoking_options)
        hypertension = st.toggle("Hypertension", key="hypertension")
        heart_disease = st.toggle("Heart disease", key="heart_disease")

    mode = st.segmented_control(
        "Decision mode",
        ["Balanced", "High sensitivity"],
        default="Balanced",
        help="High sensitivity flags more patients to catch more strokes, "
        "at the cost of more false alarms.",
    )
    submitted = st.form_submit_button(
        "Predict risk", type="primary", icon=":material/stethoscope:", key="predict"
    )

if submitted:
    patient = pd.DataFrame(
        [
            {
                "gender": gender,
                "age": age,
                "hypertension": int(hypertension),
                "heart_disease": int(heart_disease),
                "ever_married": ever_married,
                "work_type": work_type,
                "Residence_type": residence,
                "avg_glucose_level": glucose,
                "bmi": bmi,
                "smoking_status": smoking,
            }
        ]
    )
    risk = float(pipeline.predict_proba(patient)[0, 1])
    key = "screening" if mode == "High sensitivity" else "balanced"
    threshold = meta["thresholds"][key]
    base_rate = meta["stroke_base_rate"]

    st.divider()
    left, right = st.columns(2)
    left.metric("Estimated stroke risk", f"{risk:.1%}")
    right.metric("Relative to the average patient", f"{risk / base_rate:.1f}x")

    label = mode.lower() if mode else "balanced"
    if risk >= threshold:
        st.warning(
            f"Estimated risk is above the {label} threshold ({threshold:.1%}). "
            "A clinical follow-up is recommended.",
            title="Flagged: elevated risk",
        )
    else:
        st.success(
            f"Estimated risk is below the {label} threshold ({threshold:.1%}). "
            "Switch to high sensitivity mode for a more cautious screening.",
            title="Not flagged",
        )

with st.expander("About the model"):
    test = meta["test_metrics"]
    st.write(
        f"{meta['model']}. Held-out test ROC AUC: **{test['balanced']['ROC AUC']:.2f}**, "
        f"PR AUC: **{test['balanced']['PR AUC']:.2f}** "
        f"(strokes are only {meta['stroke_base_rate']:.1%} of the training data)."
    )
    st.dataframe(
        pd.DataFrame(test).T[["Accuracy", "Precision", "Recall", "F1"]].round(3),
        alt="Test-set accuracy, precision, recall and F1 for each decision threshold",
    )
    st.caption(
        "This tool is a research prototype, not a medical device. "
        "It must not replace professional medical judgement."
    )
