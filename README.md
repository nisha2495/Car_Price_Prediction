# Car_Price_Prediction
Advance Car Price Prediction using Machine Learning - Predict Second-Hand Car Price, Best Accuracy 98.4%
# 🚗 Advance Car Price Prediction

Predict Second-Hand Car Price using Machine Learning!

## 📊 Project Overview
Is project me hum car ki details (Year, Kms Driven, Fuel Type, Transmission etc.) se uski Selling Price predict karte hain.

## 🤖 Models Used
Maine 3 Machine Learning Models ko compare kiya:

| Model | R2 Score | MAE |
| :--- | :--- | :--- |
| **Gradient Boosting** | **0.984** | **0.32** |
| Random Forest | 0.983 | 0.33 |
| Linear Regression | 0.940 | 0.61 |

**🏆 Winner: Gradient Boosting - 98.4% Accuracy!**

## ✨ Features
- 🔮 Live Car Price Prediction with Sliders
- 📊 Model Comparison Table
- 📈 Feature Importance Chart
- 📉 Year vs Price Scatter Plot
- 💰 Price in Lakhs + PKR Conversion
- 🎨 Beautiful Streamlit Dashboard

## 🛠️ Tech Stack
- Python
- Streamlit
- Scikit-Learn
- Pandas, Matplotlib, Seaborn

## 🚀 How to Run
```bash
pip install -r requirements.txt
streamlit run Car_Price_Prediction.py
