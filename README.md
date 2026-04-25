# Amazon-Product-Review-Sentiment-Analysis-
# 🛒 Amazon Sentiment Analysis App

> 🚀 End-to-End Machine Learning Project | NLP + Deployment

---

## 📌 Overview

This project is a complete **Sentiment Analysis System** that predicts customer sentiment from Amazon product reviews using NLP and Machine Learning.

It classifies reviews into:

* 👍 **Good**
* 😐 **Average**
* 👎 **Poor**

The model is deployed as an interactive web application using Streamlit.

---

## 🎯 Business Use Case

Understanding customer feedback at scale helps businesses:

* Improve product quality
* Identify negative feedback early
* Enhance customer satisfaction
* Make data-driven decisions

---

## 🧠 ML Pipeline

* Data Cleaning & Preprocessing
* Feature Engineering
* Text Processing (TF-IDF)
* Model Training & Evaluation
* Model Selection
* Deployment

---

## ⚙️ Tech Stack

* **Language:** Python
* **Libraries:**

  * pandas
  * NumPy
  * scikit-learn
  * XGBoost
  * NLTK
* **Visualization:**

  * matplotlib
  * Seaborn
* **Deployment:**

  * Streamlit

---

## 📊 Model Performance

| Model               | Accuracy |
| ------------------- | -------- |
| Logistic Regression | ~81%     |
| XGBoost (Tuned)     | ~83%     |

---

## 🚀 Features

* 🔍 Real-time sentiment prediction
* 🔄 Model selection (Logistic / XGBoost / Best)
* 📊 Confidence score
* ☁️ Word Cloud visualization
* 📈 Feature importance graph
* 🎨 Interactive UI

---

## 🖥️ Run Locally

```bash
git clone https://github.com/your-username/amazon-sentiment-app.git
cd amazon-sentiment-app
pip install -r requirements.txt
python -m streamlit run app.py
```

---

## 🌐 Deployment

This app can be deployed using Streamlit Cloud:

1. Push project to GitHub
2. Connect repo to Streamlit Cloud
3. Deploy using `app.py`

---

## 📁 Project Structure

```
amazon-sentiment-app/
│
├── app.py
├── model_lr.pkl
├── model_xgb.pkl
├── label_encoder.pkl
├── best_model.pkl
├── requirements.txt
└── README.md
```

---

## ⚠️ Limitations

* Very few samples in **“poor” class**
* Model performance depends on review quality
* Not trained on real-time streaming data

---

## 🔮 Future Improvements

* Add Deep Learning (LSTM / BERT)
* Build API using FastAPI
* Improve UI/UX
* Add real-time analytics dashboard

---

## 👨‍💻 Author

**Saroj Kumar Nayak**

---

## ⭐ Support

If you like this project, give it a ⭐ on GitHub!

##   You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8504
  
  Network URL: http://192.168.1.8:8504
