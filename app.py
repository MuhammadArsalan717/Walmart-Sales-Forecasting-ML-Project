import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Walmart Sales Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================
# 2. CUSTOM CSS DESIGN
# =====================================

st.markdown("""
<style>

.stApp {
    background-color: #141D98;
}

[data-testid="stMainBlockContainer"] {
    max-width: 100%;
    padding-top: 1rem;
}

h1, h2, h3 {
    color: white;
}

.dashboard-title {
    background-color: #FFF4A3;
    color: #111111;
    text-align: center;
    font-size: 28px;
    font-weight: bold;
    padding: 10px;
    border-radius: 5px;
}

.logo-box {
    background-color: #0879CB;
    border-radius: 50%;
    width: 110px;
    height: 110px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    color: white;
    font-size: 20px;
    font-weight: bold;
}

.spark {
    color: #FFC220;
    font-size: 45px;
    line-height: 1;
}

.kpi-card {
    background-color: #087FD4;
    border-radius: 18px;
    text-align: center;
    padding: 18px 5px;
    color: white;
    min-height: 105px;
}

.kpi-card b {
    font-size: clamp(20px, 2.5vw, 36px);
}

.kpi-card small {
    display: block;
    font-size: 13px;
}

.summary-box {
    background-color: #146BC4;
    color: white;
    text-align: center;
    padding: 14px;
    border-radius: 8px;
    margin: 15px 0;
    font-weight: bold;
}

.panel-title {
    background-color: #F4EB9C;
    color: #17202A;
    padding: 12px;
    border-radius: 10px;
    font-size: 16px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# 3. DASHBOARD TITLE
# =====================================

st.markdown("""
<div class="dashboard-title">
    Walmart Stores Sales Prediction Dashboard
</div>
""", unsafe_allow_html=True)

# =====================================
# 4. SIDEBAR NAVIGATION
# =====================================

st.sidebar.title("🛒 Walmart Analytics")

page = st.sidebar.radio(
    "Select Page",
    [
        "🏠 Dashboard",
        "📈 Sales Analysis",
        "🤖 ML Forecast",
        "📋 Data Explorer"
    ]
)

st.sidebar.markdown("---")

# =====================================
# 5. DATASET LOADING
# =====================================

@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()
    return df


uploaded_file = st.sidebar.file_uploader(
    "Upload Walmart Dataset",
    type=["csv"]
)

stores_file = st.sidebar.file_uploader(
    "Upload Stores Dataset (Optional)",
    type=["csv"]
)

if uploaded_file is not None:

    df = load_data(uploaded_file)

else:

    try:
        df = load_data("Walmart.csv")

    except FileNotFoundError:

        st.info(
            "Please upload your Walmart CSV file "
            "from the sidebar."
        )

        st.stop()

# =====================================
# 6. DATA CLEANING
# =====================================

required_columns = [
    "Store",
    "Date",
    "Weekly_Sales"
]

if not set(required_columns).issubset(df.columns):

    st.error(
        "Required columns: "
        "Store, Date, Weekly_Sales"
    )

    st.stop()

df["Date"] = pd.to_datetime(
    df["Date"],
    dayfirst=True,
    errors="coerce"
)

df["Weekly_Sales"] = pd.to_numeric(
    df["Weekly_Sales"],
    errors="coerce"
)

df = df.dropna(
    subset=["Store", "Date", "Weekly_Sales"]
)

df = df.sort_values("Date")

if df.empty:

    st.error("Dataset contains no valid sales records.")

    st.stop()

# =====================================
# 7. OPTIONAL STORES DATA MERGE
# =====================================

if stores_file is not None and "Type" not in df.columns:

    stores_df = load_data(stores_file)

    if {"Store", "Type"}.issubset(stores_df.columns):

        df = df.merge(
            stores_df,
            on="Store",
            how="left"
        )

# =====================================
# 8. NUMERIC COLUMNS
# =====================================

numeric_columns = [
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment"
]

for column in numeric_columns:

    if column in df.columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

# =====================================
# 9. HOLIDAY COLUMN
# =====================================

if "IsHoliday" in df.columns:

    df["Holiday"] = (
        df["IsHoliday"]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes"])
    )

elif "Holiday_Flag" in df.columns:

    df["Holiday"] = (
        df["Holiday_Flag"]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes"])
    )

# =====================================
# 10. DATE FEATURES
# =====================================

df["Year"] = df["Date"].dt.year

df["Month"] = df["Date"].dt.to_period("M").astype(str)

# =====================================
# 11. SIDEBAR FILTERS
# =====================================

st.sidebar.header("🎛️ Dashboard Filters")

year_list = sorted(df["Year"].unique())

selected_years = st.sidebar.multiselect(
    "Select Year",
    year_list,
    default=year_list
)

filtered_df = df[
    df["Year"].isin(selected_years)
]

if "Type" in filtered_df.columns:

    type_list = sorted(
        filtered_df["Type"].dropna().unique()
    )

    selected_types = st.sidebar.multiselect(
        "Select Store Type",
        type_list,
        default=type_list
    )

    filtered_df = filtered_df[
        filtered_df["Type"].isin(selected_types)
    ]

else:

    st.sidebar.caption(
        "Store Type requires a Type column "
        "or separate stores CSV."
    )

if filtered_df.empty:

    st.warning("No data available for selected filters.")

    st.stop()

# =====================================
# 12. COLOR SETTINGS
# =====================================

BLUE = "#0078CA"

YELLOW = "#F4EB9C"

# =====================================
# 13. MONEY FORMATTING
# =====================================

def format_money(value):

    if abs(value) >= 1_000_000_000:

        return f"${value / 1_000_000_000:.2f}bn"

    elif abs(value) >= 1_000_000:

        return f"${value / 1_000_000:.2f}M"

    elif abs(value) >= 1_000:

        return f"${value / 1_000:.2f}K"

    return f"${value:,.0f}"

# =====================================
# 14. CHART DESIGN
# =====================================

def display_chart(fig, height=300):

    fig.update_layout(
        height=height,
        margin=dict(
            l=15,
            r=15,
            t=40,
            b=30
        ),
        paper_bgcolor=YELLOW,
        plot_bgcolor=YELLOW,
        font_color="#17202A",
        title_font_size=16,
        legend=dict(
            orientation="h",
            y=-0.25
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# =====================================
# 15. PANEL HEADING
# =====================================

def panel_title(title):

    st.markdown(
        f"""
        <div class="panel-title">
            {title}
        </div>
        """,
        unsafe_allow_html=True
    )

# =====================================
# 16. WEEKLY SALES FUNCTION
# =====================================

def weekly_sales(data):

    return (
        data.groupby("Date", as_index=False)
        ["Weekly_Sales"]
        .sum()
        .sort_values("Date")
    )


# =====================================
# PAGE 1: MAIN DASHBOARD
# =====================================

if page == "🏠 Dashboard":

    # KPI CALCULATIONS

    total_sales = filtered_df["Weekly_Sales"].sum()

    weekly_df = weekly_sales(filtered_df)

    avg_weekly_sales = weekly_df[
        "Weekly_Sales"
    ].mean()

    total_stores = filtered_df["Store"].nunique()

    if "Temperature" in filtered_df.columns:

        avg_temp = (
            f"{filtered_df['Temperature'].mean():.2f}"
        )

    else:

        avg_temp = "N/A"

    if "Fuel_Price" in filtered_df.columns:

        avg_fuel = (
            f"${filtered_df['Fuel_Price'].mean():.2f}"
        )

    else:

        avg_fuel = "N/A"

    # KPI ROW

    logo, c1, c2, c3, c4, c5 = st.columns(
        [1, 1.25, 1.25, 1, 1, 1.15]
    )

    with logo:

        st.markdown("""
        <div class="logo-box">
            <span class="spark">✳</span>
            Walmart
        </div>
        """, unsafe_allow_html=True)

    metrics = [
        ("Total Sales", format_money(total_sales)),
        (
            "Avg Weekly Sales",
            format_money(avg_weekly_sales)
        ),
        ("Total Stores", str(total_stores)),
        ("Avg Temperature", avg_temp),
        ("Avg Fuel Price", avg_fuel)
    ]

    for column, (label, value) in zip(
        [c1, c2, c3, c4, c5],
        metrics
    ):

        column.markdown(
            f"""
            <div class="kpi-card">
                <b>{value}</b>
                <small>{label}</small>
            </div>
            """,
            unsafe_allow_html=True
        )

    # =================================
    # BEST STORE, GROWTH, PEAK MONTH
    # =================================

    store_sales = filtered_df.groupby(
        "Store"
    )["Weekly_Sales"].sum()

    best_store = store_sales.idxmax()

    yearly_sales = filtered_df.groupby(
        "Year"
    )["Weekly_Sales"].sum()

    if (
        len(yearly_sales) > 1
        and yearly_sales.iloc[-2] != 0
    ):

        growth = (
            yearly_sales.iloc[-1]
            / yearly_sales.iloc[-2]
            - 1
        ) * 100

        growth_text = f"{growth:+.2f}%"

    else:

        growth_text = "N/A"

    peak_month = filtered_df.groupby(
        "Month"
    )["Weekly_Sales"].sum().idxmax()

    st.markdown(
        f"""
        <div class="summary-box">
            Best Store: {best_store}
            &nbsp; | &nbsp;
            YoY Growth: {growth_text}
            &nbsp; | &nbsp;
            Peak Month: {peak_month}
        </div>
        """,
        unsafe_allow_html=True
    )

    # =================================
    # MAIN DASHBOARD GRAPHS
    # =================================

    left, middle, right = st.columns(
        [1.1, 1, 1.5]
    )

    # ---------------------------------
    # GRAPH 1: TOP 10 STORES
    # ---------------------------------

    with left:

        panel_title(
            "Weekly Sales for Top 10 Stores"
        )

        top_stores = (
            store_sales
            .nlargest(10)
            .sort_values()
            .reset_index()
        )

        top_stores["Store"] = (
            "Store "
            + top_stores["Store"].astype(str)
        )

        fig1 = px.bar(
            top_stores,
            x="Weekly_Sales",
            y="Store",
            orientation="h",
            color_discrete_sequence=[BLUE]
        )

        fig1.update_layout(
            xaxis_title="Sales ($)",
            yaxis_title=""
        )

        display_chart(fig1, 580)

    # ---------------------------------
    # GRAPH 2: HOLIDAY DONUT
    # ---------------------------------

    with middle:

        panel_title("Average Sales by Holiday")

        if "Holiday" in filtered_df.columns:

            holiday_sales = (
                filtered_df.groupby(
                    "Holiday",
                    as_index=False
                )["Weekly_Sales"]
                .mean()
            )

            holiday_sales["Holiday"] = (
                holiday_sales["Holiday"]
                .map({
                    True: "Holiday",
                    False: "Non-Holiday"
                })
            )

            fig2 = px.pie(
                holiday_sales,
                names="Holiday",
                values="Weekly_Sales",
                hole=0.65,
                color_discrete_sequence=[
                    "#0078CA",
                    "#72C7EF"
                ]
            )

            fig2.update_traces(
                textposition="outside",
                textinfo="percent"
            )

            display_chart(fig2, 280)

        else:

            st.info(
                "Holiday column not available."
            )

        # -----------------------------
        # GRAPH 3: CPI TRENDS
        # -----------------------------

        panel_title("CPI Trends")

        if "CPI" in filtered_df.columns:

            cpi_df = (
                filtered_df.groupby(
                    "Date",
                    as_index=False
                )["CPI"]
                .mean()
            )

            fig3 = px.area(
                cpi_df,
                x="Date",
                y="CPI",
                color_discrete_sequence=[BLUE]
            )

            display_chart(fig3, 280)

        else:

            st.info("CPI column not available.")

    # ---------------------------------
    # GRAPH 4: WEEKLY SALES TREND
    # ---------------------------------

    with right:

        panel_title("Weekly Sales Trends")

        fig4 = px.area(
            weekly_df,
            x="Date",
            y="Weekly_Sales",
            color_discrete_sequence=[BLUE]
        )

        fig4.update_layout(
            xaxis_title="Date",
            yaxis_title="Weekly Sales"
        )

        display_chart(fig4, 280)

        # -----------------------------
        # GRAPH 5: TEMPERATURE VS SALES
        # -----------------------------

        panel_title("Temperature vs Sales")

        if "Temperature" in filtered_df.columns:

            fig5 = px.scatter(
                filtered_df,
                x="Temperature",
                y="Weekly_Sales",
                opacity=0.5,
                color_discrete_sequence=[BLUE]
            )

            fig5.update_layout(
                xaxis_title="Temperature",
                yaxis_title="Weekly Sales"
            )

            display_chart(fig5, 280)

        else:

            st.info(
                "Temperature column not available."
            )


# =====================================
# PAGE 2: SALES ANALYSIS
# =====================================

elif page == "📈 Sales Analysis":

    st.header("📈 Walmart Sales Analysis")

    st.write(
        "Analyze weekly, monthly and store-wise sales."
    )

    # WEEKLY SALES

    panel_title("Weekly Sales Analysis")

    weekly_df = weekly_sales(filtered_df)

    fig = px.line(
        weekly_df,
        x="Date",
        y="Weekly_Sales",
        markers=True,
        color_discrete_sequence=[BLUE]
    )

    display_chart(fig, 400)

    # STORE COMPARISON

    panel_title("Store-wise Sales Comparison")

    store_comparison = (
        filtered_df.groupby(
            "Store",
            as_index=False
        )["Weekly_Sales"]
        .sum()
    )

    fig = px.bar(
        store_comparison,
        x="Store",
        y="Weekly_Sales",
        color="Weekly_Sales",
        color_continuous_scale="Blues"
    )

    display_chart(fig, 400)

    # MONTHLY SALES

    panel_title("Monthly Sales Analysis")

    monthly_sales = (
        filtered_df.groupby(
            "Month",
            as_index=False
        )["Weekly_Sales"]
        .sum()
    )

    fig = px.bar(
        monthly_sales,
        x="Month",
        y="Weekly_Sales",
        color_discrete_sequence=[BLUE]
    )

    display_chart(fig, 400)

    # STORE PERFORMANCE TABLE

    st.subheader("Store Performance")

    performance = filtered_df.groupby(
        "Store"
    )["Weekly_Sales"].agg(
        ["sum", "mean", "max", "min"]
    )

    performance.columns = [
        "Total Sales",
        "Average Sales",
        "Maximum Sales",
        "Minimum Sales"
    ]

    st.dataframe(
        performance,
        use_container_width=True
    )


# =====================================
# PAGE 3: MACHINE LEARNING FORECAST
# =====================================

elif page == "🤖 ML Forecast":

    st.header("🤖 Machine Learning Forecast")

    st.write(
        "Predict future weekly sales using "
        "Random Forest Regressor."
    )

    col1, col2 = st.columns(2)

    with col1:

        selected_store = st.selectbox(
            "Select Store",
            sorted(
                filtered_df["Store"].unique()
            )
        )

    with col2:

        forecast_weeks = st.slider(
            "Select Future Weeks",
            min_value=1,
            max_value=12,
            value=4
        )

    store_df = filtered_df[
        filtered_df["Store"] == selected_store
    ]

    series = (
        store_df.groupby("Date")["Weekly_Sales"]
        .sum()
        .sort_index()
    )

    # CHECK WEEKLY CONTINUITY

    if (
        len(series) < 24
        or not series.index.to_series()
        .diff()
        .dropna()
        .eq(pd.Timedelta(days=7))
        .all()
    ):

        st.warning(
            "Please select at least 24 "
            "consecutive weekly records."
        )

    else:

        # CREATE LAG FEATURES

        X = pd.DataFrame({
            f"lag{i}": series.shift(i)
            for i in range(1, 5)
        }).dropna()

        y = series.loc[X.index]

        # CHRONOLOGICAL TRAIN/TEST SPLIT

        split = int(len(X) * 0.8)

        X_train = X.iloc[:split]
        X_test = X.iloc[split:]

        y_train = y.iloc[:split]
        y_test = y.iloc[split:]

        # RANDOM FOREST MODEL

        model = RandomForestRegressor(
            n_estimators=200,
            random_state=42
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        # MODEL EVALUATION

        mae = mean_absolute_error(
            y_test,
            y_pred
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                y_pred
            )
        )

        m1, m2 = st.columns(2)

        m1.metric(
            "Mean Absolute Error",
            f"${mae:,.2f}"
        )

        m2.metric(
            "Root Mean Squared Error",
            f"${rmse:,.2f}"
        )

        # ACTUAL VS PREDICTED

        panel_title("Actual vs Predicted Sales")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=y_test.index,
                y=y_test,
                mode="lines",
                name="Actual Sales",
                line=dict(
                    color="#0078CA",
                    width=3
                )
            )
        )

        fig.add_trace(
            go.Scatter(
                x=y_test.index,
                y=y_pred,
                mode="lines",
                name="Predicted Sales",
                line=dict(
                    color="#E8A800",
                    width=3,
                    dash="dash"
                )
            )
        )

        display_chart(fig, 400)

        # RETRAIN USING ALL AVAILABLE DATA

        model.fit(X, y)

        history = series.tolist()

        future_dates = []

        future_sales = []

        # FUTURE SALES PREDICTION

        for i in range(forecast_weeks):

            next_date = (
                series.index[-1]
                + pd.Timedelta(weeks=i + 1)
            )

            next_features = pd.DataFrame(
                [[
                    history[-1],
                    history[-2],
                    history[-3],
                    history[-4]
                ]],
                columns=X.columns
            )

            prediction = model.predict(
                next_features
            )[0]

            future_dates.append(next_date)

            future_sales.append(prediction)

            history.append(prediction)

        forecast_df = pd.DataFrame({
            "Date": future_dates,
            "Predicted Sales": future_sales
        })

        # FORECAST GRAPH

        panel_title("Future Weekly Sales Forecast")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series,
                mode="lines",
                name="Historical Sales",
                line=dict(color=BLUE)
            )
        )

        fig.add_trace(
            go.Scatter(
                x=forecast_df["Date"],
                y=forecast_df["Predicted Sales"],
                mode="lines+markers",
                name="Future Forecast",
                line=dict(
                    color="#E8A800",
                    width=3,
                    dash="dash"
                )
            )
        )

        display_chart(fig, 400)

        # FORECAST TABLE

        st.subheader("Predicted Sales Results")

        st.dataframe(
            forecast_df.style.format({
                "Predicted Sales": "${:,.2f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        # DOWNLOAD FORECAST

        st.download_button(
            label="📥 Download Forecast CSV",
            data=forecast_df.to_csv(
                index=False
            ),
            file_name="walmart_forecast.csv",
            mime="text/csv"
        )


# =====================================
# PAGE 4: DATA EXPLORER
# =====================================

elif page == "📋 Data Explorer":

    st.header("📋 Walmart Data Explorer")

    # DATASET INFORMATION

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Rows",
        filtered_df.shape[0]
    )

    col2.metric(
        "Total Columns",
        filtered_df.shape[1]
    )

    col3.metric(
        "Missing Values",
        filtered_df.isnull().sum().sum()
    )

    # ORIGINAL DATA

    st.subheader("Dataset Preview")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    # MISSING VALUES

    st.subheader("Missing Values Analysis")

    missing_values = pd.DataFrame({
        "Column": filtered_df.columns,
        "Missing Values": (
            filtered_df.isnull()
            .sum()
            .values
        )
    })

    st.dataframe(
        missing_values,
        use_container_width=True,
        hide_index=True
    )

    # STATISTICAL SUMMARY

    st.subheader("Statistical Summary")

    st.dataframe(
        filtered_df.describe(),
        use_container_width=True
    )

    # DOWNLOAD DATASET

    st.download_button(
        label="📥 Download Filtered Dataset",
        data=filtered_df.to_csv(
            index=False
        ),
        file_name="walmart_filtered_data.csv",
        mime="text/csv"
    )

# =====================================
# FOOTER
# =====================================

st.markdown("---")

st.markdown("""
<div style="
    text-align:center;
    color:white;
    padding:10px;
">
    Walmart Sales Analytics & Forecasting Dashboard
    | Powered by Streamlit & Machine Learning
</div>
""", unsafe_allow_html=True)
