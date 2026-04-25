import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np
from wordcloud import WordCloud

# ==============================
# LOAD MODELS
# ==============================
model_lr = joblib.load("model_lr.pkl")
model_xgb = joblib.load("model_xgb.pkl")
le = joblib.load("label_encoder.pkl")
best_model = joblib.load("best_model.pkl")

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(page_title="Sentiment Analyzer", layout="wide")

# ==============================
# CUSTOM UI STYLE
# ==============================
st.markdown("""
<style>
.big-font {font-size:30px !important; font-weight: bold;}
.card {
    padding:20px;
    border-radius:10px;
    background-color:#f5f5f5;
    margin-bottom:10px;
}
</style>
""", unsafe_allow_html=True)

# ==============================
# TITLE
# ==============================
st.markdown('<p class="big-font">🛒 Amazon Sentiment Analysis Dashboard</p>', unsafe_allow_html=True)

st.markdown("""
This tool helps businesses analyze customer reviews and understand sentiment trends.  
Use it to monitor product quality and customer satisfaction.
""")

# ==============================
# SIDEBAR INPUTS
# ==============================
st.sidebar.header("🔧 Input Features")

review = st.sidebar.text_area("Review Text")

discounted_price = st.sidebar.number_input("Discounted Price", value=500.0)
discount_percentage = st.sidebar.number_input("Discount Percentage", value=20.0)
rating_count = st.sidebar.number_input("Rating Count", value=1000.0)

category = st.sidebar.text_input("Category", value="electronics")

discount_range = st.sidebar.selectbox(
    "Discount Range",
    ["below 25%", "between 25%-50%", "between 50%-75%", "above 75%"]
)

model_choice = st.sidebar.selectbox(
    "🤖 Select Model",
    ["Best", "Logistic Regression", "XGBoost"]
)

# ==============================
# FEATURE ENGINEERING
# ==============================
price_ratio = discounted_price / (discounted_price + 1)

input_df = pd.DataFrame({
    'clean_review': [review],
    'discounted_price': [discounted_price],
    'discount_percentage': [discount_percentage],
    'rating_count': [rating_count],
    'price_ratio': [price_ratio],
    'category': [category],
    'discount_range': [discount_range]
})

# ==============================
# PREDICT
# ==============================
if st.button("🚀 Predict Sentiment"):

    # Model selection
    if model_choice == "Logistic Regression":
        model = model_lr
    elif model_choice == "XGBoost":
        model = model_xgb
    else:
        model = model_xgb if best_model == "xgb" else model_lr

    # Prediction
    pred_enc = model.predict(input_df)
    pred = le.inverse_transform(pred_enc)

    # ==============================
    # CONFIDENCE SCORE
    # ==============================
    try:
        prob = model.predict_proba(input_df)
        confidence = np.max(prob) * 100
    except:
        confidence = None

    # ==============================
    # DISPLAY RESULT
    # ==============================
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📊 Prediction Result")
        st.success(f"**Sentiment:** {pred[0].upper()}")

        if confidence:
            st.info(f"Confidence Score: {confidence:.2f}%")

    # ==============================
    # WORD CLOUD
    # ==============================
    with col2:
        st.markdown("### ☁️ Word Cloud")

        if review.strip() != "":
            wc = WordCloud(width=400, height=300, background_color='white').generate(review)
            plt.imshow(wc)
            plt.axis("off")
            st.pyplot(plt)
        else:
            st.warning("Enter review text to generate word cloud.")

    # ==============================
    # FEATURE IMPORTANCE
    # ==============================
    if model_choice == "XGBoost" or best_model == "xgb":

        st.markdown("### 📈 Feature Importance")

        try:
            importances = model_xgb.named_steps['model'].feature_importances_

            tfidf = model_xgb.named_steps['preprocessor'].named_transformers_['text']
            num_cols = ['discounted_price','discount_percentage','rating_count','price_ratio']
            cat_cols = model_xgb.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out()

            feature_names = list(tfidf.get_feature_names_out()) + num_cols + list(cat_cols)

            indices = np.argsort(importances)[-10:]
            top_features = [feature_names[i] for i in indices]

            plt.figure()
            plt.barh(top_features, importances[indices])
            plt.xlabel("Importance")
            st.pyplot(plt)

        except:
            st.warning("Feature importance not available.")

# ==============================
# FOOTER
# ==============================
st.markdown("---")
st.caption("Built with Machine Learning + Streamlit 🚀")