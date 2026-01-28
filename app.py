import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Smart Loan Approval System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        background: linear-gradient(to bottom right, #f0f7ff, #e6f0ff);
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(to right, #2563eb, #4f46e5);
        color: white;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 0.5rem;
        border: none;
        font-size: 1.1rem;
    }
    .stButton>button:hover {
        background: linear-gradient(to right, #1d4ed8, #4338ca);
    }
    .approved-box {
        background: linear-gradient(to right, #d1fae5, #a7f3d0);
        border: 2px solid #10b981;
        padding: 2rem;
        border-radius: 0.75rem;
        text-align: center;
    }
    .rejected-box {
        background: linear-gradient(to right, #fee2e2, #fecaca);
        border: 2px solid #ef4444;
        padding: 2rem;
        border-radius: 0.75rem;
        text-align: center;
    }
    .model-pred {
        background: white;
        color: black;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 2px solid #e5e7eb;
        text-align: center;
        margin: 0.5rem 0;
    }
    .info-box {
        background: #fef3c7;
        border: 2px solid #f59e0b;
        padding: 1.5rem;
        border-radius: 0.75rem;
        margin: 1rem 0;
    }
    .architecture-box {
        background: white;
        padding: 1.5rem;
        border-radius: 0.75rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)

# Load model artifacts
@st.cache_resource
def load_model_artifacts():
    """Load the trained model, scaler, and metadata"""
    try:
        model = joblib.load('loan_stacking_model.pkl')
        scaler = joblib.load('loan_scaler.pkl')
        metadata = joblib.load('loan_model_metadata.pkl')
        return model, scaler, metadata, True
    except FileNotFoundError:
        return None, None, None, False

model, scaler, metadata, model_loaded = load_model_artifacts()

# Title
st.markdown("<h1 style='text-align: center; color: #1e40af;'>🎯 Smart Loan Approval System</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align: center; color: #6b7280;'>Stacking Ensemble Machine Learning Model</h3>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #9ca3af;'>Combining multiple ML models for intelligent loan decision making</p>", unsafe_allow_html=True)

if model_loaded:
    st.markdown(f"<p style='text-align: center; color: #10b981;'>✓ Model loaded | Accuracy: {metadata['accuracy']:.2%}</p>", unsafe_allow_html=True)

st.markdown("---")

def get_base_model_predictions(model, X):
    """Get predictions from individual base models"""
    predictions = {}
    for name, estimator in model.named_estimators_.items():
        pred = estimator.predict(X)[0]
        if name == 'lr':
            predictions['Logistic Regression'] = 'Approved' if pred == 1 else 'Rejected'
        elif name == 'dt':
            predictions['Decision Tree'] = 'Approved' if pred == 1 else 'Rejected'
        elif name == 'knn':
            predictions['KNN'] = 'Approved' if pred == 1 else 'Rejected'
    return predictions

def prepare_input_data(form_data, feature_names):
    """Prepare input data to match training features"""
    input_dict = {
        'Dependents': int(form_data['dependents']),
        'ApplicantIncome': form_data['applicant_income'],
        'CoapplicantIncome': form_data['coapplicant_income'],
        'LoanAmount': form_data['loan_amount'],
        'Loan_Amount_Term': form_data['loan_term'],
        'Credit_History': 1 if form_data['credit_history'] == 'Yes' else 0,
        'Gender_Male': 1 if form_data['gender'] == 'Male' else 0,
        'Married_Yes': 1 if form_data['married'] == 'Yes' else 0,
        'Education_Not Graduate': 1 if form_data['education'] == 'Not Graduate' else 0,
        'Self_Employed_Yes': 1 if form_data['employment_status'] == 'Self-Employed' else 0,
        'Property_Area_Semiurban': 1 if form_data['property_area'] == 'Semi-Urban' else 0,
        'Property_Area_Urban': 1 if form_data['property_area'] == 'Urban' else 0
    }
    
    input_df = pd.DataFrame([input_dict])
    for feature in feature_names:
        if feature not in input_df.columns:
            input_df[feature] = 0
    input_df = input_df[feature_names]
    return input_df

# Sidebar
with st.sidebar:
    st.markdown("## 📝 Applicant Details")
    st.markdown("---")
    
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.radio("Marital Status", ["Yes", "No"], index=0)
    dependents = st.selectbox("Number of Dependents", ["0", "1", "2", "3"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    
    st.markdown("---")
    
    applicant_income = st.number_input("Applicant Income (₹)", min_value=0, value=5000, step=100)
    coapplicant_income = st.number_input("Co-Applicant Income (₹)", min_value=0, value=2000, step=100)
    loan_amount = st.number_input("Loan Amount (₹ thousands)", min_value=0, value=150, step=10)
    loan_term = st.selectbox("Loan Term (months)", [120, 180, 240, 360, 480], index=3)
    
    st.markdown("---")
    
    credit_history = st.radio("Credit History", ["Yes", "No"], index=0)
    employment_status = st.selectbox("Employment Status", ["Salaried", "Self-Employed"])
    property_area = st.selectbox("Property Area", ["Urban", "Semi-Urban", "Rural"])
    
    st.markdown("---")
    
    predict_button = st.button("🔘 Check Loan Eligibility (Stacking Model)", disabled=not model_loaded)
    
    st.markdown("---")
    
    st.markdown("## 🏗️ Model Architecture")
    st.markdown("""
    <div class='architecture-box'>
        <h4 style='color: #2563eb;'>Base Models (Level 0):</h4>
        <ul>
            <li>Logistic Regression</li>
            <li>Decision Tree</li>
            <li>K-Nearest Neighbors (KNN)</li>
        </ul>
        <h4 style='color: #4f46e5; margin-top: 1rem;'>Meta Model (Level 1):</h4>
        <ul>
            <li>Logistic Regression</li>
        </ul>
        <div style='background: #dbeafe; padding: 0.75rem; border-radius: 0.5rem; margin-top: 1rem;'>
            <p style='font-size: 0.85rem; margin: 0;'>
                <strong>How it works:</strong> Base models make independent predictions, 
                which are then combined by the meta-model to make the final decision.
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Main content
if predict_button and model_loaded:
    form_data = {
        'gender': gender, 'married': married, 'dependents': dependents, 'education': education,
        'applicant_income': applicant_income, 'coapplicant_income': coapplicant_income,
        'loan_amount': loan_amount, 'loan_term': loan_term, 'credit_history': credit_history,
        'employment_status': employment_status, 'property_area': property_area
    }
    
    input_df = prepare_input_data(form_data, metadata['feature_names'])
    input_df[metadata['numerical_features']] = scaler.transform(input_df[metadata['numerical_features']])
    
    final_prediction = model.predict(input_df)[0]
    prediction_proba = model.predict_proba(input_df)[0]
    confidence = max(prediction_proba) * 100
    base_predictions = get_base_model_predictions(model, input_df)
    
    total_income = applicant_income + coapplicant_income
    monthly_income = total_income / 12
    emi = (loan_amount * 1000) / loan_term
    emi_to_income_ratio = (emi / monthly_income) * 100
    
    st.markdown("## 🧠 Final Stacking Decision")
    
    if final_prediction == 1:
        st.markdown(f"""
        <div class='approved-box'>
            <h1 style='color: #047857; margin: 0;'>✅ Loan Approved</h1>
            <h3 style='color: #065f46; margin-top: 1rem;'>📊 Confidence Score: {confidence:.1f}%</h3>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class='rejected-box'>
            <h1 style='color: #b91c1c; margin: 0;'>❌ Loan Rejected</h1>
            <h3 style='color: #991b1b; margin-top: 1rem;'>📊 Confidence Score: {confidence:.1f}%</h3>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("## 📊 Base Model Predictions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        lr_pred = base_predictions['Logistic Regression']
        st.markdown(f"""
        <div class='model-pred'>
            <h4>Logistic Regression</h4>
            <h2 style='color: {"#10b981" if lr_pred == "Approved" else "#ef4444"}; margin: 0.5rem 0;'>{lr_pred}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        dt_pred = base_predictions['Decision Tree']
        st.markdown(f"""
        <div class='model-pred'>
            <h4>Decision Tree</h4>
            <h2 style='color: {"#10b981" if dt_pred == "Approved" else "#ef4444"}; margin: 0.5rem 0;'>{dt_pred}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        knn_pred = base_predictions['KNN']
        st.markdown(f"""
        <div class='model-pred'>
            <h4>K-Nearest Neighbors</h4>
            <h2 style='color: {"#10b981" if knn_pred == "Approved" else "#ef4444"}; margin: 0.5rem 0;'>{knn_pred}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("## 📈 Financial Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Income", f"₹{total_income:,.0f}")
    col2.metric("Monthly Income", f"₹{monthly_income:,.2f}")
    col3.metric("Monthly EMI", f"₹{emi:,.2f}")
    col4.metric("EMI/Income Ratio", f"{emi_to_income_ratio:.1f}%")
    
    st.markdown("---")
    st.markdown("## 💼 Business Explanation")
    
    credit_status = "good credit history" if credit_history == "Yes" else "poor credit history"
    
    if final_prediction == 1:
        explanation = f"""
        Based on the applicant's **total income of ₹{total_income:,.0f}**, **{credit_status}**, 
        and an **EMI-to-income ratio of {emi_to_income_ratio:.1f}%**, the combined predictions from 
        **Logistic Regression ({lr_pred}), Decision Tree ({dt_pred}), and K-Nearest Neighbors ({knn_pred})** 
        models indicate that the applicant is **likely to repay the loan consistently**.
        
        The **stacking ensemble model**, which combines these predictions through a meta-model (Logistic Regression), 
        recommends **loan approval** with **{confidence:.1f}% confidence**.
        
        **Key Factors Supporting Approval:**
        - ✅ Sufficient income: ₹{total_income:,.0f}/month to cover EMI of ₹{emi:,.2f}
        - ✅ {credit_status.capitalize()} demonstrates {"reliability" if credit_history == "Yes" else "risk"}
        - ✅ EMI-to-income ratio of {emi_to_income_ratio:.1f}% is {"within acceptable limits" if emi_to_income_ratio < 40 else "manageable"}
        - ✅ Majority of base models ({sum([1 for p in base_predictions.values() if p == 'Approved'])}/3) predict approval
        """
    else:
        explanation = f"""
        Based on the applicant's **total income of ₹{total_income:,.0f}**, **{credit_status}**, 
        and an **EMI-to-income ratio of {emi_to_income_ratio:.1f}%**, the combined predictions from 
        **Logistic Regression ({lr_pred}), Decision Tree ({dt_pred}), and K-Nearest Neighbors ({knn_pred})** 
        models suggest a **higher risk of loan default**.
        
        The **stacking ensemble model**, which aggregates these predictions through a meta-model, 
        recommends **loan rejection** with **{confidence:.1f}% confidence** to minimize financial risk.
        
        **Risk Factors Identified:**
        - ⚠️ Income concerns relative to loan amount
        - ⚠️ {credit_status.capitalize()} {"indicates past payment issues" if credit_history == "No" else "considerations"}
        - ⚠️ {"High" if emi_to_income_ratio > 40 else "Elevated"} EMI burden ({emi_to_income_ratio:.1f}%)
        - ⚠️ Majority of base models ({sum([1 for p in base_predictions.values() if p == 'Rejected'])}/3) predict rejection
        """
    
    st.markdown(f"<div class='info-box'>{explanation}</div>", unsafe_allow_html=True)
    
    with st.expander("📚 Understanding the Stacking Ensemble Model"):
        st.markdown("""
        ### How Stacking Works:
        **Level 0 (Base Models):**
        1. **Logistic Regression**: Statistical probability modeling
        2. **Decision Tree**: Rule-based decisions (max depth: 3)
        3. **K-Nearest Neighbors**: Similarity-based predictions (k=5)
        
        **Level 1 (Meta Model):**
        - **Logistic Regression**: Combines base predictions using 5-fold cross-validation
        
        ### Advantages:
        - ✅ More accurate than individual models
        - ✅ Reduces overfitting through diverse algorithms
        - ✅ Provides reliable confidence scores
        """)

else:
    st.markdown("## 👋 Welcome to Smart Loan Approval System")
    
    if not model_loaded:
        st.error("⚠️ **Model Not Loaded** - Please run `python train_model.py` first")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### How to Use:
        1. Enter applicant details in the sidebar
        2. Click "Check Loan Eligibility"
        3. View comprehensive analysis
        
        ### About This System:
        Uses **Stacking Ensemble** combining:
        - 🔹 Logistic Regression
        - 🔹 Decision Tree
        - 🔹 K-Nearest Neighbors
        """)
    
    with col2:
        st.info("""
        **Quick Tips:**
        ✅ Accurate income details
        ✅ Credit history is crucial
        ✅ Lower EMI ratio helps
        ✅ Stable employment matters
        """)
    
    st.markdown("---")
    st.markdown("### 📋 Sample Test Cases")
    
    col1, col2, col3 = st.columns(3)
    col1.success("**High Chance**\nIncome: ₹10K\nLoan: ₹120K\nCredit: Yes")
    col2.warning("**Medium Chance**\nIncome: ₹5K\nLoan: ₹150K\nCredit: Yes")
    col3.error("**Low Chance**\nIncome: ₹2.5K\nLoan: ₹200K\nCredit: No")

st.markdown("---")
st.markdown("<p style='text-align: center; color: #9ca3af;'>Powered by Stacking Ensemble ML</p>", unsafe_allow_html=True)