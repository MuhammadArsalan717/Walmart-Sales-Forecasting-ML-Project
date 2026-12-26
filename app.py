import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Walmart Sales Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CUSTOM CSS
st.markdown("""
<style>

/* Main Background */
.stApp {
    background: linear-gradient(135deg, #061329 0%, #0b2142 50%, #102f59 100%);
    color: #ffffff;
}

/* Main Container */
[data-testid="stMainBlockContainer"] {
    max-width: 1550px;
    padding-top: 2rem;
    padding-bottom: 3rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

/* Header */
[data-testid="stHeader"] {
    background: rgba(6, 19, 41, 0.95);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #081a35, #102d53);
    border-right: 1px solid rgba(255, 194, 32, 0.2);
}

[data-testid="stSidebar"] * {
    color: #ffffff;
}

/* Hero Section */
.hero {
    background: linear-gradient(120deg, #ffc220 0%, #ffe889 100%);
    color: #10213e;
    padding: 35px 38px;
    border-radius: 22px;
    margin: 10px 0 30px 0;
    box-shadow: 0 15px 40px rgba(0,0,0,0.35);
    border: 1px solid rgba(255,255,255,0.35);
}

.hero h1 {
    color: #10213e !important;
    font-size: 36px;
    font-weight: 900;
    margin: 0;
    line-height: 1.3;
}

.hero p {
    color: #263c5e !important;
    font-size: 16px;
    margin-top: 10px;
}

/* Section Headings */
h1, h2, h3 {
    color: #ffffff;
    font-weight: 800;
}

/* KPI Cards */
.kpi {
    background: linear-gradient(145deg, #19477e, #0a2042);
    border: 1px solid rgba(120,190,255,0.35);
    border-radius: 20px;
    padding: 23px;
    min-height: 135px;
    box-shadow: 0 12px 28px rgba(0,0,0,0.30);
    transition: all 0.3s ease;
}

.kpi:hover {
    transform: translateY(-6px);
    box-shadow: 0 18px 35px rgba(255,194,32,0.18);
    border-color: #ffc220;
}

.kpi-label {
    color: #b8d4f5;
    font-size: 13px;
    font-weight: 600;
}

.kpi-value {
    color: #ffffff;
    font-size: 29px;
    font-weight: 900;
    margin-top: 12px;
}

/* Chart Containers */
[data-testid="stPlotlyChart"] {
    background: rgba(16, 45, 83, 0.65);
    border: 1px solid rgba(120,190,255,0.2);
    border-radius: 18px;
    padding: 12px;
    box-shadow: 0 10px 25px rgba(0,0,0,0.18);
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #ffc220, #ffe889);
    color: #10213e;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: 800;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    background: #ffffff;
    color: #10213e;
    transform: translateY(-2px);
}

/* Select Boxes */
.stSelectbox > div > div,
.stMultiSelect > div > div {
    background: #17365e;
    border-radius: 10px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(120,190,255,0.25);
    border-radius: 12px;
}

/* Metric Values */
[data-testid="stMetricValue"] {
    color: #ffc220;
    font-weight: 800;
}

/* Divider */
hr {
    border-color: rgba(255,194,32,0.25);
}

/* Mobile Responsive */
@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"] {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 1.5rem;
    }

    .hero {
        padding: 24px;
    }

    .hero h1 {
        font-size: 26px;
    }

    .kpi-value {
        font-size: 23px;
    }
}

</style>
""", unsafe_allow_html=True)


# HERO HEADER
st.markdown("""
<div class="hero">
    <h1>🛒 Walmart Sales Intelligence Dashboard</h1>
    <p>Advanced Sales Analytics | Machine Learning | Revenue Forecasting</p>
</div>
""", unsafe_allow_html=True)

st.caption("Powered by Python, Pandas, Plotly & Gradient Boosting Regression")

# SIDEBAR NAVIGATION

st.sidebar.markdown("""
<div style="text-align:center; padding:15px 5px;">
    <h2 style="color:#ffc220;">🛒 WALMART</h2>
    <p style="color:#b8d4f5;">Sales Intelligence System</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "📌 MAIN NAVIGATION",
    [
        "🏠 Executive Dashboard",
        "📊 Sales Analytics",
        "🤖 ML Forecasting",
        "📁 Data Explorer"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown("""
<div style="background:#17365e; padding:15px; border-radius:12px;">
    <p style="color:#ffc220; font-weight:bold;">ML MODEL</p>
    <p style="color:white;">Gradient Boosting Regressor</p>
    <p style="color:#b8d4f5; font-size:12px;">Model Performance: R² 98.93%</p>
</div>
""", unsafe_allow_html=True)


# PAGE ROUTING

if page == "🏠 Executive Dashboard":
    st.title("🏠 Executive Dashboard")
    st.write("Welcome to Walmart Sales Intelligence Dashboard.")
    
elif page == "📊 Sales Analytics":
    st.title("📊 Sales Analytics")
    st.write("Explore sales trends, store performance and revenue.")

elif page == "🤖 ML Forecasting":
    st.title("🤖 ML Forecasting")
    st.write("Generate weekly sales predictions using the trained model.")

elif page == "📁 Data Explorer":
    st.title("📁 Data Explorer")
    st.write("Explore and filter the Walmart sales dataset.")
