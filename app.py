
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Walmart Sales Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #061329, #0b2142, #102f59);
    color: #ffffff;
}

[data-testid="stMainBlockContainer"] {
    max-width: 1550px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stHeader"] {
    background: rgba(6,19,41,0.95);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #081a35, #102d53);
    border-right: 1px solid rgba(255,194,32,0.25);
}

.hero {
    background: linear-gradient(120deg, #ffc220, #ffe889);
    color: #10213e;
    padding: 32px;
    border-radius: 22px;
    margin: 10px 0 25px 0;
    box-shadow: 0 15px 40px rgba(0,0,0,0.3);
}

.hero h1 {
    color: #10213e !important;
    font-size: 34px;
    font-weight: 900;
    margin: 0;
}

.hero p {
    color: #263c5e !important;
    font-size: 15px;
    margin-top: 8px;
}

.kpi {
    background: linear-gradient(145deg, #19477e, #0a2042);
    border: 1px solid rgba(120,190,255,0.35);
    border-radius: 18px;
    padding: 20px;
    min-height: 125px;
    box-shadow: 0 12px 28px rgba(0,0,0,0.3);
}

.kpi-label {
    color: #b8d4f5;
    font-size: 13px;
    font-weight: 600;
}

.kpi-value {
    color: #ffffff;
    font-size: 27px;
    font-weight: 900;
    margin-top: 12px;
}

.section-card {
    background: rgba(16,45,83,0.7);
    border: 1px solid rgba(120,190,255,0.2);
    border-radius: 16px;
    padding: 18px;
}

[data-testid="stPlotlyChart"] {
    background: rgba(16,45,83,0.5);
    border: 1px solid rgba(120,190,255,0.2);
    border-radius: 16px;
    padding: 10px;
}

.stButton > button {
    background: linear-gradient(135deg, #ffc220, #ffe889);
    color: #10213e;
    border: none;
    border-radius: 10px;
    font-weight: 800;
    padding: 10px 20px;
}

.stButton > button:hover {
    background: #ffffff;
    color: #10213e;
}

[data-testid="stMetricValue"] {
    color: #ffc220;
    font-weight: 800;
}

hr {
    border-color: rgba(255,194,32,0.25);
}

@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"] {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .hero {
        padding: 22px;
    }

    .hero h1 {
        font-size: 25px;
    }
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. HELPER FUNCTIONS
# =====================================================

def money(value):
    return f"${value:,.2f}"


def make_chart_layout(fig, title=None):
    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(orientation="h", y=-0.2)
    )
    return fig


def prepare_data(data):
    data = data.copy()

    required = [
        "Store", "Date", "Weekly_Sales", "Holiday_Flag",
        "Temperature", "Fuel_Price", "CPI", "Unemployment"
    ]

    missing = [col for col in required if col not in data.columns]

    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
        )

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")

    numeric_cols = [
        "Store", "Weekly_Sales", "Holiday_Flag",
        "Temperature", "Fuel_Price", "CPI", "Unemployment"
    ]

    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=required)
    data = data.sort_values(["Store", "Date"]).reset_index(drop=True)

    return data


def engineer_features(data):
    data = data.copy()
    data = data.sort_values(["Store", "Date"])

    data["Year"] = data["Date"].dt.year
    data["Month"] = data["Date"].dt.month
    data["Week"] = data["Date"].dt.isocalendar().week.astype(int)
    data["Day"] = data["Date"].dt.day
    data["Quarter"] = data["Date"].dt.quarter
    data["Holiday_Season"] = data["Month"].isin([11, 12]).astype(int)

    grouped = data.groupby("Store")["Weekly_Sales"]

    data["Previous_Week_Sales"] = grouped.shift(1)
    data["Sales_4_Weeks_Ago"] = grouped.shift(4)

    data["Rolling_4_Weeks_Avg"] = grouped.transform(
        lambda x: x.shift(1).rolling(4).mean()
    )

    data["Rolling_4_Weeks_Std"] = grouped.transform(
        lambda x: x.shift(1).rolling(4).std()
    )

    return data


FEATURES = [
    "Store",
    "Holiday_Flag",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment",
    "Month",
    "Year",
    "Week",
    "Day",
    "Holiday_Season",
    "Quarter",
    "Previous_Week_Sales",
    "Sales_4_Weeks_Ago",
    "Rolling_4_Weeks_Avg",
    "Rolling_4_Weeks_Std"
]

NUMERIC_FEATURES = [
    "Holiday_Flag",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment",
    "Month",
    "Year",
    "Week",
    "Day",
    "Holiday_Season",
    "Quarter",
    "Previous_Week_Sales",
    "Sales_4_Weeks_Ago",
    "Rolling_4_Weeks_Avg",
    "Rolling_4_Weeks_Std"
]


def build_future_features(data):
    latest_date = data["Date"].max()
    next_date = latest_date + pd.Timedelta(days=7)

    records = []

    for store in sorted(data["Store"].unique()):
        store_data = data[data["Store"] == store].sort_values("Date")

        if len(store_data) < 5:
            continue

        last = store_data.iloc[-1]
        sales = store_data["Weekly_Sales"].tail(4)

        record = {
            "Store": int(store),
            "Date": next_date,
            "Holiday_Flag": 0,
            "Temperature": last["Temperature"],
            "Fuel_Price": last["Fuel_Price"],
            "CPI": last["CPI"],
            "Unemployment": last["Unemployment"],
            "Month": next_date.month,
            "Year": next_date.year,
            "Week": int(next_date.isocalendar().week),
            "Day": next_date.day,
            "Holiday_Season": int(next_date.month in [11, 12]),
            "Quarter": next_date.quarter,
            "Previous_Week_Sales": sales.iloc[-1],
            "Sales_4_Weeks_Ago": sales.iloc[0],
            "Rolling_4_Weeks_Avg": sales.mean(),
            "Rolling_4_Weeks_Std": sales.std()
        }

        records.append(record)

    return pd.DataFrame(records)


def predict_sales(model, future):
    """
    Supports:
    - A saved sklearn Pipeline accepting raw feature columns.
    - A 60-feature Gradient Boosting model trained after
      one-hot encoding Store and passing numeric columns through.
    - A 16-feature model accepting raw feature columns.
    """

    raw = future[FEATURES].copy()

    # First try raw DataFrame. This works for a complete pipeline.
    try:
        return np.asarray(model.predict(raw)).reshape(-1)
    except Exception:
        pass

    expected = getattr(model, "n_features_in_", None)

    # 16 raw features
    if expected == 16:
        return np.asarray(model.predict(raw)).reshape(-1)

    # 60 transformed features: 45 Store columns + 15 numeric columns
    if expected == 60:
        transformed = pd.DataFrame(index=future.index)

        for store in range(1, 46):
            transformed[f"cat__Store_{store}"] = (
                future["Store"] == store
            ).astype(int)

        for col in NUMERIC_FEATURES:
            transformed[f"num__{col}"] = future[col].values

        transformed = transformed.astype(float)

        # Use stored feature names if available.
        names = getattr(model, "feature_names_in_", None)

        if names is not None:
            transformed = transformed.reindex(
                columns=list(names),
                fill_value=0
            )

        return np.asarray(
            model.predict(transformed)
        ).reshape(-1)

    raise ValueError(
        "Model input format does not match. "
        "Expected a pipeline, 16 features, or 60 encoded features. "
        "Please provide the original preprocessing pipeline if available."
    )


# =====================================================
# 4. HERO HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <h1>🛒 Walmart Sales Intelligence Dashboard</h1>
    <p>Advanced Sales Analytics | Machine Learning | Revenue Forecasting</p>
</div>
""", unsafe_allow_html=True)

st.caption(
    "Powered by Python, Pandas, Plotly & Gradient Boosting Regression"
)


# =====================================================
# 5. SIDEBAR: FILE UPLOADS
# =====================================================

st.sidebar.markdown("""
<div style="text-align:center; padding:12px 5px;">
    <h2 style="color:#ffc220;">🛒 WALMART</h2>
    <p style="color:#b8d4f5;">Sales Intelligence System</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.subheader("📂 Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload Walmart CSV",
    type=["csv"]
)

df = None

try:
    if uploaded_file is not None:
        df = prepare_data(pd.read_csv(uploaded_file))
        st.sidebar.success("Dataset uploaded successfully!")

    elif Path("Walmart.csv").exists():
        df = prepare_data(pd.read_csv("Walmart.csv"))
        st.sidebar.success("Default dataset loaded!")

except Exception as e:
    st.sidebar.error(f"Dataset error: {e}")


st.sidebar.markdown("---")
st.sidebar.subheader("🤖 Upload ML Model")

uploaded_model = st.sidebar.file_uploader(
    "Upload trained model (.pkl)",
    type=["pkl"]
)

model = None

try:
    if uploaded_model is not None:
        model = joblib.load(uploaded_model)
        st.sidebar.success("Model loaded successfully!")

    elif Path("walmart_sales_forecasting_model.pkl").exists():
        model = joblib.load("walmart_sales_forecasting_model.pkl")
        st.sidebar.success("Saved model loaded!")

except Exception as e:
    st.sidebar.error(f"Model loading error: {e}")


# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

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
<div class="section-card">
    <p style="color:#ffc220;font-weight:bold;">ML MODEL</p>
    <p>Gradient Boosting Regressor</p>
    <p style="color:#b8d4f5;font-size:12px;">
        Holdout R²: 98.93% | MAPE: 3.81%
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 7. DATA CHECK
# =====================================================

if df is None or df.empty:
    st.warning(
        "Please upload your Walmart.csv file using the sidebar "
        "to start exploring the dashboard."
    )
    st.stop()


# =====================================================
# 8. GLOBAL DATA INFORMATION
# =====================================================

total_revenue = df["Weekly_Sales"].sum()
average_sales = df["Weekly_Sales"].mean()
total_stores = df["Store"].nunique()
total_records = len(df)

monthly_sales = (
    df.groupby(df["Date"].dt.to_period("M"))["Weekly_Sales"]
    .sum()
    .reset_index()
)

monthly_sales["Month"] = monthly_sales["Date"].astype(str)


# =====================================================
# 9. PAGE 1: EXECUTIVE DASHBOARD
# =====================================================

if page == "🏠 Executive Dashboard":

    st.title("🏠 Executive Dashboard")
    st.write("A complete overview of Walmart sales performance.")

    st.markdown("### 📌 Business Performance Overview")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(
            f'<div class="kpi"><div class="kpi-label">TOTAL REVENUE</div>'
            f'<div class="kpi-value">{money(total_revenue)}</div></div>',
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            f'<div class="kpi"><div class="kpi-label">AVERAGE WEEKLY SALES</div>'
            f'<div class="kpi-value">{money(average_sales)}</div></div>',
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            f'<div class="kpi"><div class="kpi-label">TOTAL STORES</div>'
            f'<div class="kpi-value">{total_stores}</div></div>',
            unsafe_allow_html=True
        )

    with c4:
        st.markdown(
            f'<div class="kpi"><div class="kpi-label">TOTAL RECORDS</div>'
            f'<div class="kpi-value">{total_records:,}</div></div>',
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.subheader("📈 Revenue Performance")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.line(
            monthly_sales,
            x="Month",
            y="Weekly_Sales",
            markers=True,
            title="Monthly Revenue Trend"
        )
        fig.update_traces(line=dict(width=4))
        st.plotly_chart(
            make_chart_layout(fig),
            use_container_width=True
        )

    with col2:
        store_sales = (
            df.groupby("Store")["Weekly_Sales"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        fig = px.bar(
            store_sales,
            x="Store",
            y="Weekly_Sales",
            title="Top 10 Stores by Revenue",
            color="Weekly_Sales",
            color_continuous_scale="YlOrBr"
        )

        st.plotly_chart(
            make_chart_layout(fig),
            use_container_width=True
        )

    st.markdown("---")
    st.subheader("🏆 Top Performing Stores")

    top_stores = (
        df.groupby("Store")["Weekly_Sales"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    top_stores.columns = ["Store", "Total Revenue"]
    top_stores["Total Revenue"] = top_stores["Total Revenue"].round(2)

    st.dataframe(
        top_stores,
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# 10. PAGE 2: SALES ANALYTICS
# =====================================================

elif page == "📊 Sales Analytics":

    st.title("📊 Sales Analytics")
    st.write("Explore trends, stores and holiday sales.")

    st.subheader("🔎 Analytics Filters")

    col1, col2 = st.columns(2)

    with col1:
        stores = sorted(df["Store"].unique())

        selected_stores = st.multiselect(
            "Select Stores",
            stores,
            default=stores
        )

    with col2:
        years = sorted(df["Date"].dt.year.unique())

        selected_years = st.multiselect(
            "Select Years",
            years,
            default=years
        )

    filtered = df[
        df["Store"].isin(selected_stores)
        & df["Date"].dt.year.isin(selected_years)
    ]

    if filtered.empty:
        st.warning("No data available for these filters.")
        st.stop()

    st.markdown("---")

    c1, c2, c3 = st.columns(3)

    c1.metric("Filtered Revenue", money(filtered["Weekly_Sales"].sum()))
    c2.metric("Average Sales", money(filtered["Weekly_Sales"].mean()))
    c3.metric("Selected Stores", filtered["Store"].nunique())

    st.subheader("📅 Monthly Sales Analysis")

    monthly = (
        filtered.groupby(filtered["Date"].dt.month)["Weekly_Sales"]
        .sum()
        .reset_index()
    )

    monthly.columns = ["Month", "Revenue"]

    fig = px.bar(
        monthly,
        x="Month",
        y="Revenue",
        color="Revenue",
        color_continuous_scale="YlOrBr",
        title="Revenue by Month"
    )

    st.plotly_chart(
        make_chart_layout(fig),
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:
        store_comparison = (
            filtered.groupby("Store")["Weekly_Sales"]
            .sum()
            .reset_index()
        )

        fig = px.bar(
            store_comparison,
            x="Store",
            y="Weekly_Sales",
            title="Store Revenue Comparison"
        )

        st.plotly_chart(
            make_chart_layout(fig),
            use_container_width=True
        )

    with col2:
        holiday = (
            filtered.groupby("Holiday_Flag")["Weekly_Sales"]
            .mean()
            .reset_index()
        )

        holiday["Category"] = holiday["Holiday_Flag"].map({
            0: "Non-Holiday",
            1: "Holiday"
        })

        fig = px.bar(
            holiday,
            x="Category",
            y="Weekly_Sales",
            color="Category",
            title="Holiday vs Non-Holiday Average Sales",
            color_discrete_sequence=["#ffc220", "#4da6ff"]
        )

        st.plotly_chart(
            make_chart_layout(fig),
            use_container_width=True
        )

    st.subheader("📊 Sales Distribution")

    fig = px.histogram(
        filtered,
        x="Weekly_Sales",
        nbins=40,
        title="Weekly Sales Distribution"
    )

    st.plotly_chart(
        make_chart_layout(fig),
        use_container_width=True
    )


# =====================================================
# 11. PAGE 3: ML FORECASTING
# =====================================================

elif page == "🤖 ML Forecasting":

    st.title("🤖 Machine Learning Forecasting")

    st.write(
        "Generate next-week sales forecasts using the trained "
        "Gradient Boosting model."
    )

    st.markdown("### 🧠 Model Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric("R² Score", "98.93%")
    c2.metric("MAPE", "3.81%")
    c3.metric("MAE", "$38,313.33")

    st.info(
        "These are the previously measured holdout evaluation metrics "
        "from your trained model, not a new evaluation on uploaded data."
    )

    st.markdown("---")

    if model is None:
        st.warning(
            "ML model file not found. Please upload "
            "walmart_sales_forecasting_model.pkl in the sidebar."
        )

    else:
        st.subheader("🔮 Generate Next Week Forecast")

        if st.button("🚀 Generate Sales Predictions"):

            try:
                engineered = engineer_features(df)

                future = build_future_features(df)

                if future.empty:
                    st.error(
                        "Not enough weekly history to generate predictions."
                    )

                else:
                    predictions = predict_sales(model, future)

                    future["Predicted_Sales"] = predictions

                    future["Predicted_Sales"] = (
                        future["Predicted_Sales"].clip(lower=0)
                    )

                    st.session_state["forecast_result"] = future

            except Exception as e:
                st.error(f"Prediction could not be generated: {e}")

                st.caption(
                    "If your model was trained with a separate preprocessing "
                    "object, that preprocessing object may also be required."
                )

        if "forecast_result" in st.session_state:

            result = st.session_state["forecast_result"]

            total_forecast = result["Predicted_Sales"].sum()
            average_forecast = result["Predicted_Sales"].mean()

            st.markdown("### 💰 Forecast Results")

            c1, c2, c3 = st.columns(3)

            c1.metric("Total Predicted Sales", money(total_forecast))
            c2.metric("Average Store Sales", money(average_forecast))
            c3.metric("Stores Forecasted", len(result))

            fig = px.bar(
                result,
                x="Store",
                y="Predicted_Sales",
                color="Predicted_Sales",
                color_continuous_scale="YlOrBr",
                title="Predicted Sales by Store"
            )

            st.plotly_chart(
                make_chart_layout(fig),
                use_container_width=True
            )

            st.subheader("📋 Store-Level Forecast")

            display_result = result[
                ["Store", "Date", "Predicted_Sales"]
            ].copy()

            display_result["Predicted_Sales"] = (
                display_result["Predicted_Sales"].round(2)
            )

            st.dataframe(
                display_result,
                use_container_width=True,
                hide_index=True
            )

            csv_forecast = result.to_csv(index=False).encode("utf-8")

            st.download_button(
                "⬇️ Download Forecast CSV",
                data=csv_forecast,
                file_name="walmart_next_week_forecast.csv",
                mime="text/csv"
            )

            st.caption(
                "Forecast assumptions: next week's Holiday_Flag is set to 0 "
                "and the latest available economic/weather values are carried "
                "forward. Update these assumptions when future inputs are known."
            )


# =====================================================
# 12. PAGE 4: DATA EXPLORER
# =====================================================

elif page == "📁 Data Explorer":

    st.title("📁 Walmart Data Explorer")

    st.write(
        "Explore, search, filter and download your Walmart dataset."
    )

    st.markdown("### 📌 Dataset Information")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Rows", f"{len(df):,}")
    c2.metric("Total Columns", len(df.columns))
    c3.metric("Unique Stores", df["Store"].nunique())

    st.markdown("---")

    st.subheader("🔎 Filter Dataset")

    col1, col2 = st.columns(2)

    with col1:
        store_filter = st.multiselect(
            "Filter by Store",
            sorted(df["Store"].unique()),
            default=sorted(df["Store"].unique())
        )

    with col2:
        holiday_filter = st.multiselect(
            "Holiday Flag",
            sorted(df["Holiday_Flag"].unique()),
            default=sorted(df["Holiday_Flag"].unique())
        )

    search_data = df[
        df["Store"].isin(store_filter)
        & df["Holiday_Flag"].isin(holiday_filter)
    ]

    col1, col2 = st.columns(2)

    with col1:
        start_date = st.date_input(
            "Start Date",
            value=df["Date"].min().date()
        )

    with col2:
        end_date = st.date_input(
            "End Date",
            value=df["Date"].max().date()
        )

    search_data = search_data[
        (search_data["Date"].dt.date >= start_date)
        & (search_data["Date"].dt.date <= end_date)
    ]

    st.markdown("---")

    st.subheader("📋 Dataset Preview")

    st.write(f"Showing {len(search_data):,} records.")

    st.dataframe(
        search_data,
        use_container_width=True,
        hide_index=True
    )

    csv_data = search_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Filtered Dataset",
        data=csv_data,
        file_name="walmart_filtered_data.csv",
        mime="text/csv"
    )

    st.markdown("---")

    st.subheader("🧹 Data Quality")

    missing = df.isnull().sum().reset_index()
    missing.columns = ["Column", "Missing Values"]

    col1, col2 = st.columns(2)

    with col1:
        st.write("Missing Values")
        st.dataframe(
            missing,
            use_container_width=True,
            hide_index=True
        )

    with col2:
        st.write("Statistical Summary")
        st.dataframe(
            df.describe().round(2),
            use_container_width=True
        )


# =====================================================
# 13. FOOTER
# =====================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:15px;">
    <p style="color:#b8d4f5;">
        🛒 Walmart Sales Intelligence Dashboard
    </p>
    <p style="color:#8ca9cc; font-size:12px;">
        Built with Python | Streamlit | Plotly | Machine Learning
    </p>
</div>
""", unsafe_allow_html=True)
