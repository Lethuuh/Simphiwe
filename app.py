import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
@st.cache_data
def load_data():
    sales = pd.read_csv('sales_merged.csv')
    forecast = pd.read_csv('revenue_forecast.csv')
    model = joblib.load('revenue_model.pkl')
    return sales, forecast, model

sales, forecast, model = load_data()

# App title
st.set_page_config(page_title="Retail Revenue Dashboard", layout="wide")
st.title("🛍️ Retail Revenue Dashboard")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Exploration", "🔮 Forecasting", "🧠 Prediction", "🧾 About"])

# 📊 Tab 1: Data Exploration
with tab1:
    st.header("📊 Explore Sales Data")
    category = st.selectbox("Select Category", sales['category'].unique())
    location = st.selectbox("Select Location", sales['location'].unique())

    filtered = sales[(sales['category'] == category) & (sales['location'] == location)]
    daily = filtered.groupby('date')['revenue'].sum().reset_index()
    daily['date'] = pd.to_datetime(daily['date'])

    fig, ax = plt.subplots()
    sns.lineplot(data=daily, x='date', y='revenue', ax=ax)
    ax.set_title(f"Revenue Trend for {category} in {location}")
    st.pyplot(fig)

    st.subheader("📦 Revenue by Store Type")
    store_rev = filtered.groupby('store_type')['revenue'].sum()
    st.bar_chart(store_rev)

# 🔮 Tab 2: Forecasting
with tab2:
    st.header("🔮 Prophet Forecast")
    forecast['ds'] = pd.to_datetime(forecast['ds'])

    fig2, ax2 = plt.subplots()
    sns.lineplot(data=forecast, x='ds', y='yhat', label='Forecast', ax=ax2)
    sns.lineplot(data=forecast, x='ds', y='yhat_lower', label='Lower Bound', ax=ax2, linestyle='--')
    sns.lineplot(data=forecast, x='ds', y='yhat_upper', label='Upper Bound', ax=ax2, linestyle='--')
    ax2.set_title("30-Day Revenue Forecast")
    st.pyplot(fig2)

    st.dataframe(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(10), use_container_width=True)

# 🧠 Tab 3: Prediction
with tab3:
    st.header("🧠 Predict Revenue per Transaction")
    with st.form("predict_form"):
        price = st.number_input("Price", min_value=1.0, max_value=1000.0, value=100.0)
        discount = st.slider("Discount (%)", 0, 50, 10)
        units = st.slider("Units Sold", 1, 50, 5)
        day = st.selectbox("Day of Week", options=range(7))
        month = st.selectbox("Month", options=range(1,13))
        submitted = st.form_submit_button("Predict")

        if submitted:
            input_data = pd.DataFrame([[price, discount, day, month, units]], 
                                      columns=['price', 'discount_percent', 'day_of_week', 'month', 'units_sold'])
            prediction = model.predict(input_data)[0]
            st.success(f"💰 Predicted Revenue: R{prediction:.2f}")

# 🧾 Tab 4: About
with tab4:
    st.header("🧾 About This App")
    st.markdown("""
    This dashboard was built using:
    - **Google Colab** for data generation, processing, ML, and forecasting
    - **Streamlit** for interactive visualization and prediction
    - **Facebook Prophet** for time series forecasting
    - **Random Forest** for revenue prediction

    Created by **Nonjabulo** in Durban 🇿🇦  
    Powered by **Python**, **Streamlit**, and **Machine Learning**
    """)

    st.image("https://streamlit.io/images/brand/streamlit-logo-secondary-colormark-darktext.png", width=150)
