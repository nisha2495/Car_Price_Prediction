import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗", layout="wide")
st.title("🚗 Advance Car Price Prediction")
st.markdown("**Predict Second-Hand Car Price using Machine Learning | Made by Nisha**")

@st.cache_data
def load_data():
    # Sample Dataset - 1000 Cars
    np.random.seed(42)
    n = 1000
    years = np.random.randint(2010, 2024, n)
    present_price = np.random.uniform(2, 25, n)
    kms = np.random.randint(1000, 150000, n)
    fuel = np.random.choice([0,1,2], n) # 0 Petrol, 1 Diesel, 2 CNG
    seller = np.random.choice([0,1], n) # 0 Dealer, 1 Individual
    transmission = np.random.choice([0,1], n) # 0 Manual, 1 Automatic
    owner = np.random.choice([0,1,2], n)
    # Price Formula
    age = 2024 - years
    price = present_price - (age*0.7) - (kms/100000*1.5) + (transmission*1.2) + (fuel*0.5) - (owner*0.8) + np.random.normal(0, 0.5, n)
    price = np.clip(price, 0.5, 25)
    df = pd.DataFrame({
        'Year': years, 'Present_Price': present_price, 'Kms_Driven': kms,
        'Fuel_Type': fuel, 'Seller_Type': seller, 'Transmission': transmission,
        'Owner': owner, 'Selling_Price': price
    })
    return df

df = load_data()

st.sidebar.header("🔧 Car Details")
year = st.sidebar.slider("Year", 2010, 2024, 2018)
present_price = st.sidebar.slider("Present Price (Lakhs)", 2.0, 25.0, 10.0)
kms = st.sidebar.slider("Kms Driven", 1000, 150000, 30000)
fuel_type = st.sidebar.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
seller_type = st.sidebar.selectbox("Seller Type", ["Dealer", "Individual"])
transmission = st.sidebar.selectbox("Transmission", ["Manual", "Automatic"])
owner = st.sidebar.slider("Owner", 0, 2, 0)

fuel_map = {"Petrol":0, "Diesel":1, "CNG":2}
seller_map = {"Dealer":0, "Individual":1}
trans_map = {"Manual":0, "Automatic":1}

X = df.drop('Selling_Price', axis=1)
y = df['Selling_Price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results.append({"Model": name, "R2 Score": round(r2_score(y_test, pred), 3), "MAE": round(mean_absolute_error(y_test, pred), 2)})

results_df = pd.DataFrame(results)
col1, col2 = st.columns([1,1])

with col1:
    st.subheader("📊 Model Comparison")
    st.dataframe(results_df, use_container_width=True)
    best = results_df.loc[results_df['R2 Score'].idxmax()]
    st.success(f"🏆 Best Model: {best['Model']} | Accuracy: {best['R2 Score']*100:.1f}%")
    st.subheader("🔮 Live Prediction")
    input_data = [[year, present_price, kms, fuel_map[fuel_type], seller_map[seller_type], trans_map[transmission], owner]]
    rf = models["Random Forest"]
    prediction = rf.predict(input_data)[0]
    st.metric("Predicted Car Price", f"{prediction:.2f} Lakhs")
    st.metric("In PKR (Approx)", f"{prediction*3.5:.2f} Lakhs PKR")
    if prediction > 15:
        st.success("💎 Premium Car!")
    elif prediction > 8:
        st.warning("🚗 Mid-Range Car")
    else:
        st.info("✅ Budget Friendly Car!")

with col2:
    st.subheader("📈 Feature Importance")
    importances = rf.feature_importances_
    feat_df = pd.DataFrame({"Feature": X.columns, "Importance": importances}).sort_values("Importance", ascending=True)
    fig, ax = plt.subplots()
    ax.barh(feat_df['Feature'], feat_df['Importance'], color='#FF4B4B')
    st.pyplot(fig)
    st.subheader("📉 Year vs Price")
    fig2, ax2 = plt.subplots()
    sns.scatterplot(data=df, x='Year', y='Selling_Price', ax=ax2, color='#1E90FF', alpha=0.5)
    ax2.set_title("Nayi Car = Zyada Price")
    st.pyplot(fig2)

st.subheader("📋 Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)