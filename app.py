import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# Page Configuration
st.set_page_config(
    page_title="Student Outcome Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Embedded Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #f4f6f9;
    }
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    .header-box {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    .header-box h1 {
        color: white;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .header-box p {
        color: #e0e7ff;
        font-size: 1.05rem;
        margin: 0;
    }
    .section-card {
        background-color: #ffffff;
        padding: 1.25rem 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #2a5298;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
        margin-bottom: 1.25rem;
    }
    .section-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #1e3c72;
        margin-bottom: 0.75rem;
    }
    .result-card {
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        color: white;
        margin-top: 1.5rem;
        animation: fadeIn 0.5s ease-in-out;
        box-shadow: 0 4px 14px rgba(0,0,0,0.12);
    }
    .result-success {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
    }
    .result-warning {
        background: linear-gradient(135deg, #cb2d3e 0%, #ef473a 100%);
    }
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        font-weight: 600;
        font-size: 1.1rem;
        padding: 0.75rem;
        border-radius: 8px;
        border: none;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 15px rgba(42, 82, 152, 0.3);
        color: white;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
    <div class="header-box">
        <h1>🎓 Student Outcome Prediction Portal</h1>
        <p>Powered by Decision Tree Classifier &bull; Enter student metrics below to evaluate predicted outcome and confidence.</p>
    </div>
""", unsafe_allow_html=True)

# Load Model (Update MODEL_PATH to match your exact .pkl filename)
MODEL_PATH = "decisioncc.pkl"

@st.cache_resource
def load_model(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as file:
        return pickle.load(file)

model = load_model(MODEL_PATH)

if model is None:
    st.error(f"⚠️ Model file `{MODEL_PATH}` not found. Place it in the same directory as `app.py` and update `MODEL_PATH` if your filename is different.")
    st.stop()

# Input Form
with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)

    # Column 1: Background & Financials
    with col1:
        st.markdown('<div class="section-card"><div class="section-title">1. Background & Financials</div></div>', unsafe_allow_html=True)
        first_gen_label = st.selectbox("First-Generation Student", ["No", "Yes"])
        scholarship_label = st.selectbox("Receiving Scholarship", ["No", "Yes"])
        high_school_gpa = st.number_input("High School GPA", min_value=0.0, max_value=4.0, value=3.20, step=0.05)
        admission_score = st.number_input("Admission Score", min_value=0.0, max_value=100.0, value=75.0, step=1.0)
        tuition_debt = st.number_input("Tuition Debt ($)", min_value=0.0, max_value=200000.0, value=12000.0, step=500.0)

    # Column 2: Engagement & Wellbeing
    with col2:
        st.markdown('<div class="section-card"><div class="section-title">2. Engagement & Wellbeing</div></div>', unsafe_allow_html=True)
        attendance_pct = st.slider("Attendance Percentage (%)", min_value=0.0, max_value=100.0, value=85.0, step=0.5)
        study_hours_week = st.number_input("Study Hours / Week", min_value=0.0, max_value=100.0, value=15.0, step=0.5)
        part_time_job_hours = st.number_input("Part-Time Job Hours / Week", min_value=0.0, max_value=60.0, value=10.0, step=1.0)
        lms_logins_week = st.number_input("LMS Logins / Week", min_value=0.0, max_value=100.0, value=12.0, step=1.0)
        stress_index = st.slider("Stress Index (0 - 10)", min_value=0.0, max_value=10.0, value=5.0, step=0.1)

    # Column 3: Academic Performance
    with col3:
        st.markdown('<div class="section-card"><div class="section-title">3. Academic Performance</div></div>', unsafe_allow_html=True)
        sem1_gpa = st.number_input("Semester 1 GPA", min_value=0.0, max_value=4.0, value=3.00, step=0.05)
        sem1_credits_passed_pct = st.slider("Sem 1 Credits Passed (%)", min_value=0.0, max_value=100.0, value=85.0, step=1.0)
        sem2_gpa = st.number_input("Semester 2 GPA", min_value=0.0, max_value=4.0, value=3.10, step=0.05)
        final_gpa = st.number_input("Final GPA", min_value=0.0, max_value=4.0, value=3.15, step=0.05)

    submitted = st.form_submit_button("🔍 Predict Outcome")

# Prediction Logic
if submitted:
    first_generation = 1 if first_gen_label == "Yes" else 0
    scholarship = 1 if scholarship_label == "Yes" else 0

    feature_names = [
        "first_generation",
        "scholarship",
        "high_school_gpa",
        "admission_score",
        "attendance_pct",
        "study_hours_week",
        "part_time_job_hours",
        "lms_logins_week",
        "stress_index",
        "tuition_debt",
        "sem1_gpa",
        "sem1_credits_passed_pct",
        "sem2_gpa",
        "final_gpa",
    ]

    input_df = pd.DataFrame([[
        first_generation,
        scholarship,
        high_school_gpa,
        admission_score,
        attendance_pct,
        study_hours_week,
        part_time_job_hours,
        lms_logins_week,
        stress_index,
        tuition_debt,
        sem1_gpa,
        sem1_credits_passed_pct,
        sem2_gpa,
        final_gpa,
    ]], columns=feature_names)

    try:
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]
        classes = list(model.classes_)

        prob_class_0 = probabilities[0] * 100
        prob_class_1 = probabilities[1] * 100

        # Adjust label text if your target encoding differs (e.g., 1 = At-Risk vs 1 = Retained)
        if prediction == 1:
            st.markdown(f"""
                <div class="result-card result-warning">
                    <h2>Predicted Class: {prediction}</h2>
                    <p style="font-size: 1.3rem; margin: 0;">Confidence: <strong>{prob_class_1:.1f}%</strong></p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class="result-card result-success">
                    <h2>Predicted Class: {prediction}</h2>
                    <p style="font-size: 1.3rem; margin: 0;">Confidence: <strong>{prob_class_0:.1f}%</strong></p>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("### Probability Breakdown")
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.metric(label=f"Class {classes[0]} Probability", value=f"{prob_class_0:.1f}%")
            st.progress(int(round(prob_class_0)))
        with p_col2:
            st.metric(label=f"Class {classes[1]} Probability", value=f"{prob_class_1:.1f}%")
            st.progress(int(round(prob_class_1)))

    except Exception as e:
        st.error(f"Prediction failed: {e}")
