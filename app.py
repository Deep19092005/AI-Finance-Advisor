import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from finance_ai import *

# Page settings
st.set_page_config(page_title="AI Finance Advisor", page_icon="💰", layout="wide")

# Hide Streamlit menu and deploy button
hide_streamlit = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
"""
st.markdown(hide_streamlit, unsafe_allow_html=True)

# Colorful UI styling
st.markdown("""
<style>

.stApp {
background: linear-gradient(135deg,#1f4037,#99f2c8);
}

h1{
color:white;
text-align:center;
}

</style>
""", unsafe_allow_html=True)

st.title("💰 AI Personal Finance Advisor")

st.write("Upload your transaction CSV file to analyze your spending.")

# Upload CSV
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

# Sample CSV download
sample_csv = """date,amount,category
2024-01-01,1200,Food
2024-01-02,500,Transport
2024-01-03,2000,Shopping
2024-01-04,1500,Food
"""

st.download_button(
    "📥 Download Sample CSV",
    sample_csv,
    "sample_transactions.csv",
    "text/csv"
)

# Process uploaded file
if uploaded_file:

    try:

        df = load_data(uploaded_file)

        required_columns = ["date", "amount", "category"]

        if not all(col in df.columns for col in required_columns):

            st.warning(
                "⚠️ Your file is not in the correct format.\n\n"
                "Please upload a CSV file containing these columns:\n"
                "date, amount, category"
            )
            st.stop()

        st.success("✅ File uploaded successfully!")

    except Exception:

        st.error(
            "❌ Your file is not in the correct format.\n\n"
            "Expected CSV format:\n"
            "date,amount,category"
        )
        st.stop()

    # Show data
    st.subheader("📄 Transaction Data")
    st.dataframe(df, use_container_width=True)

    total, category = spending_summary(df)
    score = financial_health_score(df)
    anomalies = detect_anomalies(df)

    # Dashboard metrics
    st.subheader("📊 Financial Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("💸 Total Spending", f"₹ {total}")

    with col2:
        st.metric("📂 Categories", len(category))

    with col3:
        st.metric("💚 Financial Health Score", score)

    st.divider()

    # Category chart
    st.subheader("📊 Category Spending")

    fig1, ax1 = plt.subplots()

    colors = ["#91ff00","#00ffee","#9dff00ff","#5500ff","#ea00ff"]

    ax1.bar(category.index, category.values, color=colors)

    plt.xticks(rotation=45)

    st.pyplot(fig1)

    st.divider()

    # Expense prediction
    st.subheader("📈 Future Expense Prediction")

    forecast = predict_future_expense(df)

    fig, ax = plt.subplots(figsize=(12,5))

    ax.plot(
        forecast['ds'],
        forecast['yhat'],
        marker='o',
        color="#ff0015"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Predicted Spending")

    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))

    plt.xticks(rotation=45)

    plt.tight_layout()

    st.pyplot(fig)

    st.divider()

    # Anomaly detection
    st.subheader("⚠️ Unusual Transactions")

    st.dataframe(anomalies)