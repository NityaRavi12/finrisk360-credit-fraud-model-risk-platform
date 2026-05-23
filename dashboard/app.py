import streamlit as st
import numpy as np

from src.monitoring.psi import calculate_psi, interpret_psi


st.set_page_config(
    page_title="FinRisk360 Dashboard",
    layout="wide",
)

st.title("FinRisk360: Credit Scoring, Fraud Detection & Model Risk Platform")

st.markdown(
    '''
    This dashboard demonstrates a unified fintech risk platform covering:
    fraud detection, credit underwriting, model explainability, MLflow tracking,
    and PSI-based model monitoring.
    '''
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Fraud Model ROC-AUC", "Demo")
    st.metric("Fraud Review Threshold", "0.70")

with col2:
    st.metric("Credit Model ROC-AUC", "Demo")
    st.metric("Manual Review Band", "0.20 - 0.45")

with col3:
    expected_scores = np.random.normal(loc=0.30, scale=0.10, size=1000)
    actual_scores = np.random.normal(loc=0.38, scale=0.12, size=1000)
    psi_value = calculate_psi(expected_scores, actual_scores)

    st.metric("PSI Drift Score", round(psi_value, 4))
    st.write(interpret_psi(psi_value))

st.subheader("Business Value")
st.write(
    '''
    FinRisk360 connects fraud prevention, credit decisioning, and model risk governance
    into one platform. This mirrors real fintech workflows where models need to be
    accurate, explainable, monitored, and operationalized.
    '''
)
