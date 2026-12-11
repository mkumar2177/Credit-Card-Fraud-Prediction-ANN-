# FraudGuard AI — Credit Card Fraud Detection || mk umar


An experimental credit-card transaction scoring application built with a trained **Artificial Neural Network (ANN)**, TensorFlow, and Streamlit.

FraudGuard AI reports the model's estimated fraud probability and threshold-based class. These machine-learning estimates are not guaranteed fraud determinations.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Deep%20Learning-ANN-blue?style=for-the-badge" />
</p>

## Overview

The notebook trains the model from `credit_card_fraud_dataset.csv`. It uses an 80/20 stratified train/test split, fits a `StandardScaler` on the training partition, applies SMOTE to the training partition, and trains a binary-classification ANN. The dataset contains 100,000 records with 1,000 records labeled as fraud.

## Features

- ANN-based fraud prediction using TensorFlow/Keras.
- Transaction analysis based on amount, merchant, type, location and time.
- SMOTE for handling imbalanced datasets.
- StandardScaler and Label Encoding for preprocessing.
- Real-time prediction through Streamlit.
- Model probability and top-class score for each prediction.
- Input examples loaded from the project dataset.
- Pre-trained model, scaler, and label-encoder artifacts.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| TensorFlow & Keras | ANN model |
| Scikit-learn | Data preprocessing |
| Imbalanced-learn | SMOTE for notebook training |
| NumPy & Pandas | Data processing |
| Streamlit | Interactive web application |

## Model Architecture

- Input Layer: 8 Features
- Hidden Layer 1: 64 Neurons (ReLU)
- Dropout: 0.3
- Hidden Layer 2: 32 Neurons (ReLU)
- Dropout: 0.2
- Hidden Layer 3: 16 Neurons (ReLU)
- Output Layer: 1 Neuron (Sigmoid)
- Optimizer: Adam
- Loss: Binary Crossentropy
- Epochs: 20
- Fraud decision threshold: probability greater than 0.5

The model input order is `Amount`, `MerchantID`, `TransactionType`, `Location`, `Year`, `Month`, `Day`, `Hour`. Categorical values are encoded using the notebook's fitted `LabelEncoder` instances.

## Dataset

- Total transactions: 100,000
- Non-fraud labels (`IsFraud = 0`): 99,000
- Fraud labels (`IsFraud = 1`): 1,000
- Dataset date range: October 21, 2023 to October 21, 2024
- Training/testing split: 80:20, stratified
- Imbalance handling: SMOTE on the training partition

## Project Structure

```text
Credit-Card-Fraud-Prediction-ANN-/
│
├── appann.py
├── fraud_model.keras
├── scaler.pkl
├── label_encoders.pkl
├── credit_card_fraud_dataset.csv
├── requirements.txt
└── README.md
```

## Run locally or deploy

```bash
git clone https://github.com/mkumar2177/Credit-Card-Fraud-Prediction-ANN-.git
cd Credit-Card-Fraud-Prediction-ANN-
python -m venv .venv
# Activate .venv using the command for your operating system.
pip install -r requirements.txt
streamlit run appann.py
```

Use Python 3.13 for the pinned TensorFlow and scikit-learn versions. Deploy the repository with `appann.py` as the Streamlit entry point. Keep `fraud_model.keras`, `scaler.pkl`, and `label_encoders.pkl` alongside the app; the app reports an actionable error if one is missing or incompatible. `credit_card_fraud_dataset.csv` is used for dataset insights and example inputs.

The notebook is the source of truth for training. Run its preprocessing, training, and export cells to regenerate all three model artifacts. The app does not retrain the model at startup.

## Future Improvements

- Evaluate fraud detection precision and recall on a held-out test set.
- Add validated, model-supported explanation methods.
- Build transaction analytics dashboards.
- Deploy the application online.

## Author

**Mohd Khalid Umar (mk umar)**

B.Tech – Information Technology

Interested in Data Science, Machine Learning, Deep Learning and AI.

[GitHub](https://github.com/mkumar2177) • [Portfolio](https://mkumar2177-portfolio.vercel.app/)

---

<p align="center">
  <b>Built with Python, Deep Learning & Streamlit</b>
  <br/>
  If you like this project, consider giving it a ⭐
</p>
