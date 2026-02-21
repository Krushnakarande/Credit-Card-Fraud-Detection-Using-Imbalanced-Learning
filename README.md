# 💳 Credit Card Fraud Detection Using Imbalanced Learning

An end-to-end machine learning project for detecting fraudulent credit card transactions using imbalanced learning techniques and a real-time web dashboard.

---

## 🚀 Project Overview

Financial fraud detection is a highly imbalanced classification problem where fraudulent transactions represent a very small fraction of total transactions.

This project builds and evaluates machine learning models using:

- SMOTE (Synthetic Minority Oversampling Technique)
- Logistic Regression
- Random Forest
- ROC-AUC evaluation
- Confusion Matrix analysis
- Streamlit Web Dashboard

---

## 📊 Dataset

- Source: Kaggle Credit Card Fraud Detection Dataset
- Total Transactions: 284,807
- Fraud Cases: 492 (0.17%)
- Features: 30 anonymized PCA components + Time + Amount

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Matplotlib
- Streamlit

---

## 🧠 Machine Learning Approach

1. Data preprocessing and train-test split
2. Handling class imbalance using SMOTE
3. Training:
   - Logistic Regression
   - Random Forest
4. Evaluation using:
   - Precision
   - Recall
   - ROC-AUC Score
   - Confusion Matrix

---

## 📈 Results

- Achieved high ROC-AUC score (~94%+ depending on parameters)
- Improved fraud detection recall using SMOTE
- Analyzed trade-offs between false positives and false negatives

---

## 🌐 Web Dashboard

Built an interactive dashboard using Streamlit to:

- Visualize fraud distribution
- Display dataset overview
- Train and evaluate models
- Monitor classification performance

Run locally:

```
streamlit run dashboard.py
```

---

## 📂 Project Structure

```
fraud-detection-project/
│
├── data/
│   └── creditcard.csv
│
├── src/
│   ├── preprocessing.py
│   ├── model.py
│   ├── evaluation.py
│
├── dashboard.py
├── app.py
├── requirements.txt
└── README.md
```

---

## ▶️ Installation

Clone the repository:

```
git clone <your-repo-link>
cd fraud-detection-project
```

Create virtual environment:

```
python -m venv .venv
.\.venv\Scripts\activate
```

Install dependencies:

```
pip install -r requirements.txt
```

Run project:

```
python app.py
```

Run dashboard:

```
streamlit run dashboard.py
```

---

## 📌 Key Learning Outcomes

- Handling imbalanced datasets
- Model evaluation beyond accuracy
- Business impact of false positives vs false negatives
- Building production-style ML project structure
- Deploying ML models via web dashboard

---

## 👨‍💻 Author

Krushna Karande  
Information Technology Student  
Aspiring Software & ML Engineer
