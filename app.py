import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.title("AI-Based Risk & Fraud Detection")
st.subheader("PwC - Risk and Compliance Project")

data = {
    'amount': [100, 500, 1000, 5000, 20000, 300, 800, 15000, 200, 10000],
    'location_risk': [0, 0, 1, 1, 1, 0, 0, 1, 0, 1],
    'time_risk': [0, 0, 1, 1, 1, 0, 0, 1, 0, 1],
    'fraud': [0, 0, 1, 1, 1, 0, 0, 1, 0, 1]
}
df = pd.DataFrame(data)

X = df[['amount', 'location_risk', 'time_risk']]
y = df['fraud']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test))

st.write(f"Model Accuracy: {accuracy*100:.0f}%")

st.header("Check Transaction")

amount = st.number_input("Transaction Amount", min_value=0, value=5000)
location = st.selectbox("Location Risk? 0=Safe, 1=Risky", [0, 1])
time = st.selectbox("Time Risk? 0=Day, 1=Night", [0, 1])

if st.button("Predict"):
    prediction = model.predict([[amount, location, time]])[0]
    if prediction == 1:
        st.error("HIGH RISK - Possible Fraud - Block Transaction")
    else:
        st.success("LOW RISK - Safe Transaction - Allow")