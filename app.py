import joblib
import pandas as pd
import streamlit as st

# Importing this module is required so joblib can rebuild the saved pipeline.
from bank_features import add_features  # noqa: F401

st.set_page_config(page_title="Term Deposit Predictor", page_icon="🏦", layout="centered")


@st.cache_resource
def load_artifact():
    return joblib.load("bank_model.joblib")


artifact = load_artifact()
model = artifact["pipeline"]
threshold = artifact["threshold"]
base_rate = artifact["base_rate"]
feature_columns = artifact["feature_columns"]

st.title("🏦 Term Deposit Subscription Predictor")
st.write(
    "Estimate how likely a bank customer is to subscribe to a term deposit, "
    "so the marketing team can prioritise who to call first."
)

with st.sidebar:
    st.header("About the model")
    st.write(f"**Model:** {artifact['model_name']}")
    st.write(f"**Decision threshold:** {threshold:.2f}")
    st.write(f"**Average subscription rate:** {base_rate:.1%}")
    metrics = artifact.get("metrics", {})
    if metrics:
        st.subheader("Hold-out test results")
        for name, value in metrics.items():
            st.write(f"{name}: {value:.3f}")
    st.caption(
        "Call duration is deliberately not used: it is only known after the call, "
        "so using it would leak the answer."
    )

JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed", "unknown"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

st.subheader("Customer profile")
c1, c2 = st.columns(2)
with c1:
    age = st.number_input("Age", 18, 100, 35)
    job = st.selectbox("Job", JOBS, index=4)
    marital = st.selectbox("Marital status", ["married", "single", "divorced"])
    education = st.selectbox("Education", ["primary", "secondary", "tertiary", "unknown"], index=2)
    balance = st.number_input("Average yearly balance (euros)", value=1500, step=100)
with c2:
    default = st.selectbox("Credit in default?", ["no", "yes"])
    housing = st.selectbox("Housing loan?", ["no", "yes"])
    loan = st.selectbox("Personal loan?", ["no", "yes"])

st.subheader("Campaign details")
c3, c4 = st.columns(2)
with c3:
    contact = st.selectbox("Contact type", ["cellular", "telephone", "unknown"])
    month = st.selectbox("Month of contact", MONTHS, index=4)
    day = st.number_input("Day of month", 1, 31, 15)
    campaign = st.number_input("Contacts in this campaign (including this one)", 1, 60, 1)
with c4:
    prev_contacted = st.checkbox("Contacted in a previous campaign?")
    pdays = st.number_input("Days since previous contact", 0, 900, 90) if prev_contacted else -1
    previous = st.number_input("Contacts before this campaign", 0, 60, 1 if prev_contacted else 0)
    poutcome = st.selectbox(
        "Outcome of previous campaign",
        ["success", "failure", "other", "unknown"] if prev_contacted else ["unknown"],
    )

submitted = st.button("Predict", type="primary")

if submitted:
    row = {
        "age": age, "job": job, "marital": marital, "education": education,
        "default": default, "balance": balance, "housing": housing, "loan": loan,
        "contact": contact, "day": day, "month": month, "campaign": campaign,
        "pdays": pdays, "previous": previous, "poutcome": poutcome,
    }
    X_new = pd.DataFrame([row])[feature_columns]
    proba = float(model.predict_proba(X_new)[0, 1])

    st.divider()
    st.subheader("Result")
    m1, m2 = st.columns(2)
    m1.metric("Subscription probability", f"{proba:.1%}")
    m2.metric("Vs. average customer", f"{proba / base_rate:.1f}x", help="Probability divided by the overall subscription rate")
    st.progress(min(max(proba, 0.0), 1.0))

    if proba >= threshold:
        st.success("High-priority prospect: worth calling.")
    else:
        st.info("Lower-priority prospect: contact later or through a cheaper channel.")
    st.caption(
        f"Customers with a probability of at least {threshold:.0%} are flagged as high priority. "
        "This threshold was chosen on cross-validated predictions from the training data only."
    )
