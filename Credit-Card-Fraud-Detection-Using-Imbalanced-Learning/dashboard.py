import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.preprocessing import load_data, split_data, apply_smote
from src.model import train_random_forest

st.title("💳 Credit Card Fraud Detection Dashboard")


df = load_data("data/creditcard.csv")

st.subheader("Dataset Overview")
st.write(df.head())

st.subheader("Fraud Distribution")
fraud_count = df['Class'].value_counts()

fig, ax = plt.subplots()
ax.bar(["Legitimate", "Fraud"], fraud_count)
st.pyplot(fig)


X_train, X_test, y_train, y_test = split_data(df)
X_train_res, y_train_res = apply_smote(X_train, y_train)

model = train_random_forest(X_train_res, y_train_res)

st.success("Model Trained Successfully ✅")