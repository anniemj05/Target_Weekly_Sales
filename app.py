
import streamlit as st
import pandas as pd
import joblib
import calendar
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Weekly Sales Forecasting",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "Model"


# ==========================================
# LOAD CUSTOM CSS
# ==========================================

def load_css():
    css_file = BASE_DIR / "style.css"

    with open(css_file, "r", encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )


load_css()


# ==========================================
# 2. LOAD SAVED MODELS
# ==========================================

reg_model = joblib.load(
    MODEL_DIR / "linear_regression_model.joblib"
)

clf_model = joblib.load(
    MODEL_DIR / "logistic_regression_model.joblib"
)

reg_scaler = joblib.load(
    MODEL_DIR / "reg_scaler.joblib"
)

clf_scaler = joblib.load(
    MODEL_DIR / "clf_scaler.joblib"
)

train_median = joblib.load(
    MODEL_DIR / "train_median.joblib"
)


# ==========================================
# 3. LOAD HISTORICAL DATA
# ==========================================

historical_data = pd.read_csv(
    BASE_DIR / "Walmart.csv"
)

historical_data["Date"] = pd.to_datetime(
    historical_data["Date"],
    errors="coerce"
)

historical_data = historical_data[
    historical_data["Store"] == 1
].copy()

historical_data = historical_data.dropna(
    subset=["Date", "Weekly_Sales"]
)

historical_data = historical_data.sort_values(
    "Date"
)


# ==========================================
# 4. DASHBOARD HEADER
# ==========================================

st.markdown(
    """
    <div class="dashboard-header">
        <div class="header-tag">RETAIL ANALYTICS</div>
        <h1>Weekly Sales Forecasting</h1>
        <p>
            Forecast weekly store sales and identify
            potential high-demand weeks using machine learning.
        </p>
        <div class="header-meta">
            <span>Walmart Dataset</span>
            <span class="meta-dot">●</span>
            <span>Pilot Store: Store 1</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 5. INPUTS AND FORECAST RESULTS
# ==========================================

input_col, result_col = st.columns(
    [1, 1.1],
    gap="large"
)


# ==========================================
# INPUT FORM
# ==========================================

with input_col:

    st.markdown(
        """
        <div class="section-heading">
            <span class="section-number">01</span>
            <span>Forecast Inputs</span>
        </div>
        <p class="section-description">
            Enter the details for the week you want to forecast.
        </p>
        """,
        unsafe_allow_html=True
    )

    with st.container(border=True):

        with st.form("sales_prediction_form"):

            holiday = st.selectbox(
                "Is this a holiday week?",
                ["No", "Yes"]
            )

            temperature = st.number_input(
                "Temperature (°F)",
                value=65.0,
                step=1.0
            )

            fuel_price = st.number_input(
                "Fuel Price ($)",
                value=2.80,
                step=0.01
            )

            cpi = st.number_input(
                "Consumer Price Index (CPI)",
                value=211.5,
                step=0.1
            )

            unemployment = st.number_input(
                "Unemployment Rate (%)",
                value=7.5,
                step=0.1
            )

            month = st.selectbox(
                "Select Month",
                options=list(range(1, 13)),
                format_func=lambda x: calendar.month_name[x]
            )

            sales_lag_1 = st.number_input(
                "Previous Week's Sales ($)",
                min_value=0.0,
                value=1600000.0,
                step=10000.0
            )

            predict_button = st.form_submit_button(
                "Generate Sales Forecast",
                use_container_width=True
            )


# ==========================================
# GENERATE PREDICTIONS
# ==========================================

if predict_button:

    input_data = pd.DataFrame([{
        "Holiday_Flag": 1 if holiday == "Yes" else 0,
        "Temperature": temperature,
        "Fuel_Price": fuel_price,
        "CPI": cpi,
        "Unemployment": unemployment,
        "Month": month,
        "sales_lag_1": sales_lag_1
    }])

    reg_input = reg_scaler.transform(input_data)
    clf_input = clf_scaler.transform(input_data)

    sales_prediction = reg_model.predict(
        reg_input
    )[0]

    demand_prediction = clf_model.predict(
        clf_input
    )[0]

    st.session_state["sales_prediction"] = sales_prediction
    st.session_state["demand_prediction"] = demand_prediction


# ==========================================
# DISPLAY FORECAST RESULTS
# ==========================================

with result_col:

    st.markdown(
        """
        <div class="section-heading">
            <span class="section-number">02</span>
            <span>Forecast Results</span>
        </div>
        <p class="section-description">
            Your predicted sales and expected demand category.
        </p>
        """,
        unsafe_allow_html=True
    )

    with st.container(border=True):

        if "sales_prediction" in st.session_state:

            sales_prediction = st.session_state["sales_prediction"]
            demand_prediction = st.session_state["demand_prediction"]

            st.markdown(
                '<div class="result-label">PREDICTED WEEKLY SALES</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f'<div class="forecast-value">${sales_prediction:,.2f}</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="result-divider"></div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="result-label">EXPECTED DEMAND</div>',
                unsafe_allow_html=True
            )

            if demand_prediction == 1:

                st.markdown(
                    """
                    <div class="demand-status high-demand">
                        <span class="status-dot"></span>
                        High Demand Expected
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    """
                    <div class="demand-status low-demand">
                        <span class="status-dot"></span>
                        Low Demand Expected
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.caption(
                f"Classification threshold: ${train_median:,.2f} "
                "(training median)"
            )

            st.caption(
                "Sales and demand predictions are generated "
                "by two separate machine learning models."
            )

        else:

            st.markdown(
                """
                <div class="empty-result">
                    <div class="empty-icon">↗</div>
                    <h3>Your forecast will appear here</h3>
                    <p>
                        Enter the store information on the left
                        and select Generate Sales Forecast.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )


# ==========================================
# 6. HISTORICAL SALES STATISTICS
# ==========================================

st.markdown(
    """
    <div class="section-heading history-heading">
        <span class="section-number">03</span>
        <span>Historical Sales Performance</span>
    </div>
    <p class="section-description">
        A summary of historical weekly sales for Walmart Store 1.
    </p>
    """,
    unsafe_allow_html=True
)

average_sales = historical_data["Weekly_Sales"].mean()
highest_sales = historical_data["Weekly_Sales"].max()
lowest_sales = historical_data["Weekly_Sales"].min()

metric1, metric2, metric3 = st.columns(3, gap="medium")

with metric1:
    st.metric(
        "Average Weekly Sales",
        f"${average_sales:,.2f}"
    )

with metric2:
    st.metric(
        "Highest Weekly Sales",
        f"${highest_sales:,.2f}"
    )

with metric3:
    st.metric(
        "Lowest Weekly Sales",
        f"${lowest_sales:,.2f}"
    )


# ==========================================
# 7. HISTORICAL SALES CHART
# ==========================================

st.markdown(
    """
    <div class="section-heading history-heading">
        <span class="section-number">04</span>
        <span>Weekly Sales Trend</span>
    </div>
    <p class="section-description">
        Explore how Store 1's weekly sales changed over time.
    </p>
    """,
    unsafe_allow_html=True
)

with st.container(border=True):

    chart_data = historical_data.set_index("Date")[
        ["Weekly_Sales"]
    ]

    st.line_chart(
        chart_data,
        y="Weekly_Sales",
        y_label="Weekly Sales ($)",
        x_label="Date"
    )


# ==========================================
# 8. PROJECT INFORMATION
# ==========================================

with st.expander("About this project"):

    st.write(
        """
        This project uses historical Walmart sales data
        to explore weekly sales forecasting and demand
        classification.

        **Machine learning algorithms:**

        - Linear Regression: predicts weekly sales.
        - Logistic Regression: classifies demand as high or low.

        The application focuses on Store 1 as a pilot store.
        """
    )

    st.write(
        "High demand is defined using the median weekly "
        "sales value from the training data."
    )


# ==========================================
# 9. FOOTER
# ==========================================

st.markdown(
    """
    <div class="dashboard-footer">
        Academic Project · Weekly Sales Forecasting
        for Retail Store Operations
    </div>
    """,
    unsafe_allow_html=True
)
