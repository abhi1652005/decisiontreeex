import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Student Outcome Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = "decisioncc.pkl"

FEATURE_COLS = [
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

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #f3f6fb 0%, #e9eff8 100%);
        }
        .hero-banner {
            background: linear-gradient(135deg, #0f2942 0%, #1d5b8c 60%, #2575a8 100%);
            color: #ffffff;
            padding: 1.75rem 2rem;
            border-radius: 16px;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 24px rgba(15, 41, 66, 0.14);
        }
        .hero-banner h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.9rem;
            font-weight: 700;
            color: #ffffff;
        }
        .hero-banner p {
            margin: 0;
            color: #dce9f5;
            font-size: 0.98rem;
        }
        .group-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #0f2942;
            padding: 0.55rem 0.85rem;
            margin-bottom: 0.75rem;
            background: #ffffff;
            border-left: 4px solid #1d5b8c;
            border-radius: 0 8px 8px 0;
            box-shadow: 0 2px 6px rgba(15, 41, 66, 0.05);
        }
        .outcome-card {
            padding: 1.35rem 1.5rem;
            border-radius: 14px;
            color: #ffffff;
            margin: 0.75rem 0 1.25rem 0;
            box-shadow: 0 8px 20px rgba(0, 0, 0, 0.10);
        }
        .outcome-pos {
            background: linear-gradient(135deg, #0f766e 0%, #16a34a 100%);
        }
        .outcome-alt {
            background: linear-gradient(135deg, #b45309 0%, #dc2626 100%);
        }
        .outcome-card h2 {
            margin: 0 0 0.25rem 0;
            font-size: 1.5rem;
            color: #ffffff;
        }
        .outcome-card p {
            margin: 0;
            font-size: 1.05rem;
            color: #f0fdf4;
        }
        div[data-testid="stFormSubmitButton"] > button {
            width: 100%;
            height: 3rem;
            border: none;
            border-radius: 10px;
            font-weight: 700;
            font-size: 1rem;
            color: #ffffff;
            background: linear-gradient(135deg, #0f2942 0%, #1d5b8c 100%);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


model = load_model(MODEL_PATH)

st.markdown(
    """
    <div class="hero-banner">
        <h1>🎓 Student Outcome Predictor</h1>
        <p>Decision Tree inference app using <code>decisioncc.pkl</code> · Single-student form &amp; batch CSV scoring</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if model is None:
    st.error(f"Could not find `{MODEL_PATH}` in the app directory.")
    st.stop()

tab_single, tab_batch = st.tabs(["Single Student", "Batch CSV"])

with tab_single:
    with st.form("student_form"):
        c1, c2, c3 = st.columns(3, gap="large")

        with c1:
            st.markdown('<div class="group-title">Background &amp; Financials</div>', unsafe_allow_html=True)
            first_gen = st.selectbox("First-Generation Student", options=[("No", 0), ("Yes", 1)], format_func=lambda x: x[0])[1]
            scholarship = st.selectbox("Scholarship Recipient", options=[("No", 0), ("Yes", 1)], format_func=lambda x: x[0])[1]
            high_school_gpa = st.number_input("High School GPA", min_value=0.0, max_value=4.0, value=3.20, step=0.05)
            admission_score = st.number_input("Admission Score", min_value=0.0, max_value=100.0, value=75.0, step=1.0)
            tuition_debt = st.number_input("Tuition Debt", min_value=0.0, max_value=500000.0, value=12000.0, step=500.0)

        with c2:
            st.markdown('<div class="group-title">Engagement &amp; Wellbeing</div>', unsafe_allow_html=True)
            attendance_pct = st.slider("Attendance (%)", min_value=0.0, max_value=100.0, value=85.0, step=0.5)
            study_hours_week = st.number_input("Study Hours / Week", min_value=0.0, max_value=100.0, value=15.0, step=0.5)
            part_time_job_hours = st.number_input("Part-Time Job Hours / Week", min_value=0.0, max_value=80.0, value=10.0, step=1.0)
            lms_logins_week = st.number_input("LMS Logins / Week", min_value=0.0, max_value=200.0, value=12.0, step=1.0)
            stress_index = st.slider("Stress Index", min_value=0.0, max_value=10.0, value=5.0, step=0.1)

        with c3:
            st.markdown('<div class="group-title">Academic Performance</div>', unsafe_allow_html=True)
            sem1_gpa = st.number_input("Semester 1 GPA", min_value=0.0, max_value=4.0, value=3.00, step=0.05)
            sem1_credits_passed_pct = st.slider("Sem 1 Credits Passed (%)", min_value=0.0, max_value=100.0, value=85.0, step=1.0)
            sem2_gpa = st.number_input("Semester 2 GPA", min_value=0.0, max_value=4.0, value=3.10, step=0.05)
            final_gpa = st.number_input("Final GPA", min_value=0.0, max_value=4.0, value=3.15, step=0.05)

        submitted = st.form_submit_button("Run Prediction")

    if submitted:
        row = pd.DataFrame(
            [[
                first_gen,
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
            ]],
            columns=FEATURE_COLS,
        )

        pred = model.predict(row)[0]
        probs = model.predict_proba(row)[0]
        classes = list(model.classes_)
        pred_idx = classes.index(pred)
        confidence = probs[pred_idx] * 100.0

        card_cls = "outcome-pos" if pred == 0 else "outcome-alt"
        st.markdown(
            f"""
            <div class="outcome-card {card_cls}">
                <h2>Predicted Class: {pred}</h2>
                <p>Model confidence: <strong>{confidence:.1f}%</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m_cols = st.columns(len(classes))
        for col, cls_label, p in zip(m_cols, classes, probs):
            pct = p * 100.0
            with col:
                st.metric(f"Class {cls_label}", f"{pct:.1f}%")
                st.progress(min(max(int(round(pct)), 0), 100))

with tab_batch:
    st.write("Upload a CSV containing the 14 required feature columns to score multiple records.")
    sample_df = pd.DataFrame(columns=FEATURE_COLS)
    st.download_button(
        "Download CSV Template",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="student_features_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        missing = [c for c in FEATURE_COLS if c not in df_in.columns]
        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
        else:
            X_batch = df_in[FEATURE_COLS]
            preds = model.predict(X_batch)
            probs = model.predict_proba(X_batch)
            classes = list(model.classes_)

            out = df_in.copy()
            out["predicted_class"] = preds
            out["confidence_pct"] = np.round(np.max(probs, axis=1) * 100.0, 1)
            for i, cls_label in enumerate(classes):
                out[f"prob_class_{cls_label}_pct"] = np.round(probs[:, i] * 100.0, 1)

            st.dataframe(out, use_container_width=True)
            st.download_button(
                "Download Predictions CSV",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="decisioncc_predictions.csv",
                mime="text/csv",
            )
