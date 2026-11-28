import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="SubLyra | Climate-Smart Finance & Financial Inclusion Prediction", page_icon="🌱", layout="wide")

st.title("🌱 SubLyra: Climate-Smart Finance & Financial Inclusion Prediction")
st.markdown("Predict financial readiness and match unbanked individuals or micro-businesses to green loans.")

st.divider()

@st.cache_resource
def load_model():
    return joblib.load("SubLyra_model.joblib")

model = load_model()

# Simple User Inputs
st.subheader("1. Enter Applicant Details")
is_biz = st.radio("Applicant Type", ["Micro-Entrepreneur (Business)", "Everyday Individual"]) == "Micro-Entrepreneur (Business)"
mobile = st.checkbox("Owns a Mobile Phone", value=True)
internet = st.checkbox("Has Internet Access", value=True)
agri = st.checkbox("Sells Agricultural Goods", value=False)
age = st.slider("Age", 18, 75, 35)
inc_q = st.slider("Income Tier (1 = Poorest, 5 = Richest)", 1, 5, 3)
educ = st.selectbox("Education Level (1 = Primary, 2 = Secondary, 3 = Tertiary)", [1, 2, 3], index=1)

# Predict Score
user_data = {
    'is_micro_entrepreneur': int(is_biz),
    'mobileowner': int(mobile),
    'internetaccess': int(internet),
    'age': age,
    'is_female': 1,
    'educ': educ,
    'inc_q': inc_q,
    'is_urban': 0,
    'emp_in': 1,
    'fin37': int(agri),
    'fin14a': int(internet)
}

input_df = pd.DataFrame([{col: user_data.get(col, 0) for col in model.feature_names_in_}])
score = float(model.predict_proba(input_df)[0, 1]) * 100

# show result and loan match
st.divider()
st.subheader("2. Underwriting Decision")
st.metric("Financial Readiness Score", f"{score:.1f} / 100")

if score >= 65:
    st.success("✅ **APPROVED for Green Micro-Credit**")
    if is_biz and agri:
        st.write("**Recommended Product:** Solar Irrigation & Cold-Storage Loan (replaces diesel pumps).")
    elif is_biz:
        st.write("**Recommended Product:** Solar Shop Power & Eco-Inventory Credit Line.")
    else:
        st.write("**Recommended Product:** Pay-As-You-Go Home Solar Kit & Clean Cookstove Loan.")
elif score >= 40:
    st.warning("🟡 **TIER 2: Start with Mobile Savings** — Build 90 days of digital history to unlock green credit.")
else:
    st.error("🔴 **TIER 3: Foundational Onboarding** — Refer to mobile/digital ID inclusion partner first.")