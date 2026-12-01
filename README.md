# Credit Card Fraud Detection System

An AI-powered fraud detection application built using **Artificial Neural Networks (ANN), TensorFlow, and Streamlit** to identify potentially fraudulent credit card transactions.

The system analyzes transaction details and predicts whether a transaction is legitimate or fraudulent, along with a prediction confidence score.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Deep%20Learning-ANN-blue?style=for-the-badge" />
</p>

## Overview

This project implements an end-to-end Deep Learning workflow using transaction data containing 100,000 records. It uses SMOTE to handle class imbalance and an ANN model for binary classification.

## Features

- ANN-based fraud prediction using TensorFlow/Keras.
- Transaction analysis based on amount, merchant, type, location and time.
- SMOTE for handling imbalanced datasets.
- StandardScaler and Label Encoding for preprocessing.
- Real-time prediction through Streamlit.
- Confidence score for every prediction.
- Pre-trained model integration.

## Application Preview

<!-- Add your application screenshots here -->

<p align="center">
  <img src="screenshots/dashboard.png" width="85%" alt="Fraud Detection Dashboard"/>
</p>

<p align="center">
  <img src="screenshots/fraud-result.png" width="42%" alt="Fraud Detection Result"/>
  &nbsp;
  <img src="screenshots/legitimate-result.png" width="42%" alt="Legitimate Transaction Result"/>
</p>

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| TensorFlow & Keras | ANN model |
| Scikit-learn | Data preprocessing |
| Imbalanced-learn | SMOTE |
| NumPy & Pandas | Data processing |
| Streamlit | Interactive web application |

## Model Architecture

- Input Layer: 8 Features
- Hidden Layer 1: 64 Neurons (ReLU)
- Hidden Layer 2: 32 Neurons (ReLU)
- Hidden Layer 3: 16 Neurons (ReLU)
- Output Layer: 1 Neuron (Sigmoid)
- Optimizer: Adam
- Loss: Binary Crossentropy
- Epochs: 20

## Dataset

- Total Transactions: 100,000
- Legitimate Transactions: 99,000
- Fraudulent Transactions: 1,000
- Training/Testing Split: 80:20
- Imbalance Handling: SMOTE

## Project Structure

```text
Credit-Card-Fraud-Detection/
│
├── app.py
├── fraud_model.keras
├── scaler.pkl
├── label_encoders.pkl
├── credit_card_fraud_dataset.csv
├── screenshots/
│   ├── dashboard.png
│   ├── fraud-result.png
│   └── legitimate-result.png
├── requirements.txt
└── README.md
```

## Run Locally

```bash
git clone https://github.com/mkumar2177/Credit-Card-Fraud-Detection.git

cd Credit-Card-Fraud-Detection

pip install -r requirements.txt

streamlit run app.py
```

## Model Performance

The model was evaluated on 20,000 test transactions.

| Metric | Result |
|---|---:|
| Accuracy | 75% |
| Fraud Precision | 0.01 |
| Fraud Recall | 0.28 |
| Fraud F1-Score | 0.02 |

*Performance reflects the current experimental model and can be improved further.*

## Future Improvements

- Improve fraud detection precision and recall.
- Add confusion matrix and ROC-AUC visualizations.
- Integrate SHAP for model explainability.
- Build transaction analytics dashboards.
- Deploy the application online.

## Author

**Mohd Khalid Umar (MK Umar)**

B.Tech – Information Technology

Interested in Data Science, Machine Learning, Deep Learning and AI.

[GitHub](https://github.com/mkumar2177) • [Portfolio](https://mkumar2177-portfolio.vercel.app/)

---

<p align="center">
  <b>Built with Python, Deep Learning & Streamlit</b>
  <br/>
  If you like this project, consider giving it a ⭐
</p>
