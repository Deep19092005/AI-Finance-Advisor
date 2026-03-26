import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from prophet import Prophet

def load_data(file):

    df = pd.read_csv(file)
    df['date'] = pd.to_datetime(df['date'])

    return df


def spending_summary(df):

    total_spent = df['amount'].sum()

    category_spending = df.groupby('category')['amount'].sum()

    return total_spent, category_spending


def financial_health_score(df, income=50000):

    expenses = df['amount'].sum()

    savings = income - expenses

    score = max(0, min(100, (savings / income) * 100))

    return round(score,2)


def detect_anomalies(df):

    model = IsolationForest(contamination=0.1)

    df['anomaly'] = model.fit_predict(df[['amount']])

    anomalies = df[df['anomaly'] == -1]

    return anomalies


def predict_future_expense(df):

    data = df[['date','amount']]

    data = data.rename(columns={'date':'ds','amount':'y'})

    model = Prophet()

    model.fit(data)

    future = model.make_future_dataframe(periods=30)

    forecast = model.predict(future)

    return forecast