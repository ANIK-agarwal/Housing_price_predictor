# q3.py
import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# 1. Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data.csv")  # <-- your dataset file
    return df

data = load_data()

# -----------------------------
# 2. Preprocessing
# -----------------------------
def preprocess_data(df):
    y = df["price"]   # target column
    X = df.drop(["id", "date", "price"], axis=1)  # drop non-features

    # Encode categorical columns if any (e.g., waterfront, view, condition, grade, zipcode)
    X = pd.get_dummies(X, drop_first=True)

    return X, y

X, y = preprocess_data(data)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# 3. Train Models
# -----------------------------
lin_model = LinearRegression().fit(X_train, y_train)
ridge_model = Ridge(alpha=1.0).fit(X_train, y_train)
lasso_model = Lasso(alpha=0.001).fit(X_train, y_train)
gb_model = GradientBoostingRegressor().fit(X_train, y_train)

models = {
    "Linear Regression": lin_model,
    "Ridge Regression": ridge_model,
    "Lasso Regression": lasso_model,
    "Gradient Boosting": gb_model
}

# -----------------------------
# 4. Streamlit Dashboard
# -----------------------------
st.set_page_config(page_title="House Price Prediction App", layout="wide")

st.title("🏡 Advanced House Price Prediction Dashboard")

# Tabs
tab1, tab2, tab3 = st.tabs(["📊 EDA", "🔮 Prediction", "📈 Insights"])

# -----------------------------
# Tab 1: EDA
# -----------------------------
with tab1:
    st.header("Exploratory Data Analysis")
    st.write("### Price Distribution")
    fig, ax = plt.subplots()
    sns.histplot(y, bins=40, ax=ax, color="skyblue")
    st.pyplot(fig)

    st.write("### Correlation Heatmap")
    corr = data.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10,6))
    sns.heatmap(corr, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# -----------------------------
# Tab 2: Prediction
# -----------------------------
with tab2:
    st.header("Predict House Price")

    # Example inputs
    bedrooms = st.slider("Bedrooms", 1, 10, 3)
    bathrooms = st.slider("Bathrooms", 1, 5, 2)
    sqft_living = st.number_input("Living Area (sq ft)", 500, 10000, 2000)
    floors = st.slider("Floors", 1, 3, 1)
    waterfront = st.selectbox("Waterfront", [0, 1])
    view = st.slider("View Score", 0, 4, 0)
    condition = st.slider("Condition (1-5)", 1, 5, 3)
    grade = st.slider("Grade (1-13)", 1, 13, 7)
    yr_built = st.number_input("Year Built", 1900, 2025, 2000)
    zipcode = st.selectbox("Zipcode", data["zipcode"].unique())

    # Build input row
    input_dict = {
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "sqft_living": sqft_living,
        "floors": floors,
        "waterfront": waterfront,
        "view": view,
        "condition": condition,
        "grade": grade,
        "yr_built": yr_built,
        "zipcode": zipcode
    }
    input_df = pd.DataFrame([input_dict])

    # Encode categorical
    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=X.columns, fill_value=0)

    # Predict with best model
    prediction = gb_model.predict(input_df)[0]
    st.subheader(f"💰 Predicted Price: ${prediction:,.2f}")

# -----------------------------
# Tab 3: Insights
# -----------------------------
with tab3:
    st.header("Model Insights")

    # Compare models
    results = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        results[name] = {
            "R2": r2_score(y_test, y_pred),
            "MAE": mean_absolute_error(y_test, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred))
        }

    st.write("### Model Performance Comparison")
    st.dataframe(pd.DataFrame(results).T)

    # Feature importance (Gradient Boosting)
    st.write("### Feature Importance (Gradient Boosting)")
    feat_imp = pd.Series(gb_model.feature_importances_, index=X.columns).sort_values(ascending=False)[:20]
    fig, ax = plt.subplots(figsize=(10,6))
    sns.barplot(x=feat_imp.values, y=feat_imp.index, ax=ax, palette="viridis")
    st.pyplot(fig)
