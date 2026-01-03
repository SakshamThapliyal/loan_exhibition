import streamlit as st
import pandas as pd
from joblib import load

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

# ---------------- Sidebar ----------------
st.sidebar.title("🏦 Loan Approval App")
st.sidebar.markdown(
    """
    **Machine Learning Based Loan Prediction**
    
    This application predicts whether a loan will be **Approved** or **Rejected**
    based on applicant financial and personal details.
    """
)

st.sidebar.info("📌 Model: Trained ML Pipeline\n📌 Dataset: Loan Approval Dataset")

# ---------------- Main Title ----------------
st.markdown(
    "<h1 style='text-align: center;'>Loan Approval Prediction System</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align: center;'>Fill in the applicant details below and click <b>Predict</b></p>",
    unsafe_allow_html=True
)

st.divider()

# ---------------- Load Model ----------------
model = load("./Loan_Status_Model.joblib")

# ---------------- Input Layout ----------------
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Personal Details")
    gender = st.selectbox('Gender', ['Male', 'Female'], index=0)
    married = st.selectbox('Married', ['Yes', 'No'], index=0)
    dependents = st.selectbox('Dependents', ['0', '1', '2', '3+'], index=0)
    education = st.selectbox('Education', ['Graduate', 'Not Graduate'], index=0)

with col2:
    st.subheader("💼 Employment & Income")
    self_employed = st.selectbox('Self Employed', ['Yes', 'No'], index=1)
    applicant_income = st.number_input(
        'Applicant Income',
        min_value=0,
        max_value=100000,
        value=5000
    )
    coapplicant_income = st.number_input(
        'Coapplicant Income',
        min_value=0.0,
        max_value=50000.0,
        value=0.0
    )

with col3:
    st.subheader("🏠 Loan & Credit Details")
    loan_amount = st.number_input(
        'Loan Amount in Dollars',
        min_value=0.0,
        max_value=1000.0,
        value=100.0
    )
    loan_amount_term = st.number_input(
        'Loan Amount Term (months)',
        min_value=12.0,
        max_value=480.0,
        value=360.0
    )
    credit_history = st.selectbox('Credit History', [1.0, 0.0], index=0)
    property_area = st.selectbox(
        'Property Area',
        ['Urban', 'Semiurban', 'Rural'],
        index=0
    )

st.divider()

# ---------------- Predict Button ----------------
predict_col1, predict_col2, predict_col3 = st.columns([2, 1, 2])

with predict_col2:
    predict_btn = st.button("🔍 Predict Loan Approval", use_container_width=True)

# ---------------- Prediction ----------------
if predict_btn:
    input_df = pd.DataFrame([{
        'Gender': gender,
        'Married': married,
        'Dependents': dependents,
        'Education': education,
        'Self_Employed': self_employed,
        'ApplicantIncome': applicant_income,
        'CoapplicantIncome': coapplicant_income,
        'LoanAmount': loan_amount,
        'Loan_Amount_Term': loan_amount_term,
        'Credit_History': credit_history,
        'Property_Area': property_area
    }])

    prediction = model.predict(input_df)[0]

    st.divider()

    if prediction == 1:
        st.success("✅ **Loan Approved!**\n\nThe applicant is eligible for loan approval.")
    else:
        st.error("❌ **Loan Not Approved**\n\nThe applicant does not meet approval criteria.")
