# === STEP 9: DEPLOYMENT - Streamlit App (app.py) ===

import streamlit as st
import pandas as pd
import joblib

# Load the trained model
@st.cache_resource
def load_model():
    return joblib.load('churn_model.pkl')

model = load_model()

st.title("📱 Telco Customer Churn Predictor")
st.write("Enter customer details below to predict churn.")

# Input form - two columns for clean layout
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    phone = st.selectbox("Phone Service", ["No", "Yes"])
    multiple = st.selectbox("Multiple Lines", ["No", "No phone service", "Yes"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_sec = st.selectbox("Online Security", ["No", "No internet service", "Yes"])
    online_bk = st.selectbox("Online Backup", ["No", "No internet service", "Yes"])
    device = st.selectbox("Device Protection", ["No", "No internet service", "Yes"])

with col2:
    tech = st.selectbox("Tech Support", ["No", "No internet service", "Yes"])
    stream_tv = st.selectbox("Streaming TV", ["No", "No internet service", "Yes"])
    stream_mov = st.selectbox("Streaming Movies", ["No", "No internet service", "Yes"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["No", "Yes"])
    payment = st.selectbox("Payment Method", 
                          ["Bank transfer (automatic)", 
                           "Credit card (automatic)", 
                           "Electronic check", 
                           "Mailed check"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0)
    total = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=800.0)

if st.button("🔮 Predict Churn"):
    # Prepare input for the model
    senior_val = 1 if senior == "Yes" else 0
    
    input_df = pd.DataFrame({
        'gender': [gender],
        'SeniorCitizen': [senior_val],
        'Partner': [partner],
        'Dependents': [dependents],
        'PhoneService': [phone],
        'MultipleLines': [multiple],
        'InternetService': [internet],
        'OnlineSecurity': [online_sec],
        'OnlineBackup': [online_bk],
        'DeviceProtection': [device],
        'TechSupport': [tech],
        'StreamingTV': [stream_tv],
        'StreamingMovies': [stream_mov],
        'Contract': [contract],
        'PaperlessBilling': [paperless],
        'PaymentMethod': [payment],
        'tenure': [tenure],
        'MonthlyCharges': [monthly],
        'TotalCharges': [total]
    })
    
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]
    
    if pred == 1:
        st.error(f"**CHURN** (Probability: {prob:.1%})")
    else:
        st.success(f"**STAY** (Probability: {prob:.1%})")

# Batch prediction section
st.subheader("📊 Batch Prediction")
uploaded = st.file_uploader("Upload CSV file (must have the same 19 columns as training data)", type=["csv"])

if uploaded:
    batch_df = pd.read_csv(uploaded)
    preds = model.predict(batch_df)
    probs = model.predict_proba(batch_df)[:, 1]
    
    batch_df['Predicted_Churn'] = preds
    batch_df['Churn_Probability_%'] = (probs * 100).round(1)
    
    st.dataframe(batch_df)
    st.download_button("⬇️ Download Predictions", 
                       batch_df.to_csv(index=False), 
                       "churn_predictions.csv", 
                       "text/csv")