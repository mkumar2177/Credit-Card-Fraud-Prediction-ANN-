# FraudGuard AI | Intelligent Credit Card Fraud Detection

<p align="center">
  <img src="https://readme-typing-svg.herokuapp.com?font=Fira+Code&weight=600&size=25&pause=900&color=2563EB&center=true&vCenter=true&width=750&lines=FraudGuard+AI;Deep+Learning+%7C+Neural+Networks;Intelligent+Transaction+Analysis;Detecting+Patterns+Through+AI" alt="Animated Project Introduction"/>
</p>

<p align="center">
  <strong>AI-Powered Credit Card Transaction Fraud Detection System</strong>
  <br/>
  An experimental deep learning application for analyzing transaction patterns and estimating potential fraud probability.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/Deep%20Learning-ANN-7C3AED?style=for-the-badge"/>
</p>

<p align="center">
  <a href="https://github.com/mkumar2177/Credit-Card-Fraud-Prediction-ANN-">
    <img src="https://img.shields.io/badge/VIEW_SOURCE_CODE-181717?style=for-the-badge&logo=github&logoColor=white"/>
  </a>
  <a href="https://github.com/mkumar2177/Credit-Card-Fraud-Prediction-ANN-/issues">
    <img src="https://img.shields.io/badge/REPORT_AN_ISSUE-DC2626?style=for-the-badge&logo=github&logoColor=white"/>
  </a>
</p>

---

## Navigation

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-features">Features</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-dataset">Dataset</a> •
  <a href="#-workflow">Workflow</a> •
  <a href="#-installation">Installation</a> •
  <a href="#-author">Author</a>
</p>

---

## Overview

**FraudGuard AI** is an experimental credit card fraud detection application powered by an Artificial Neural Network (ANN), TensorFlow and Streamlit.

The system analyzes transaction attributes and estimates the probability that a transaction belongs to the fraud class.

It combines deep learning with data preprocessing and imbalance-handling techniques to explore patterns in highly imbalanced financial transaction data.

### The Problem

Credit card fraud detection is a challenging machine learning problem because fraudulent transactions generally represent a very small proportion of total transactions.

A model trained on an imbalanced dataset can achieve misleadingly high accuracy while failing to identify fraudulent transactions.

### The Solution

FraudGuard AI uses:

- Artificial Neural Networks for binary classification.
- SMOTE to address class imbalance during training.
- StandardScaler for numerical feature normalization.
- Label Encoding for categorical features.
- Streamlit for interactive transaction scoring.

<details>
<summary><strong>What makes this project interesting?</strong></summary>

1. Works with a highly imbalanced transaction dataset.
2. Uses a multi-layer neural network rather than a basic classification algorithm.
3. Separates model training from application inference.
4. Uses saved preprocessing artifacts to maintain consistent input transformations.
5. Provides probability-based predictions through an interactive interface.

</details>

> **Important:** FraudGuard AI provides experimental machine-learning estimates, not verified fraud determinations. Its predictions should not be used as the sole basis for financial decisions or automatically blocking transactions.

---

## Project Highlights

<p align="center">
  <img src="https://img.shields.io/badge/Total_Transactions-100K-2563EB?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Input_Features-8-7C3AED?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/ANN_Layers-3_Hidden-0F766E?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Training_Epochs-20-F97316?style=for-the-badge"/>
</p>

| Component | Implementation |
|---|---|
| Dataset | 100,000 transactions |
| Classification | Binary Classification |
| Model | Artificial Neural Network |
| Framework | TensorFlow / Keras |
| Imbalance Handling | SMOTE |
| Feature Scaling | StandardScaler |
| Categorical Encoding | LabelEncoder |
| Frontend | Streamlit |
| Output | Fraud Probability and Predicted Class |

---

## Features

### Core Capabilities

- **ANN-Based Prediction:** Neural network-based transaction classification.
- **Fraud Probability:** Estimated probability of a transaction belonging to the fraud class.
- **Transaction Analysis:** Uses amount, merchant, transaction type, location and time.
- **SMOTE Integration:** Oversampling applied to the training partition.
- **Data Preprocessing:** StandardScaler and LabelEncoder.
- **Interactive Dashboard:** Streamlit-based prediction interface.
- **Pretrained Model:** Loads an exported TensorFlow model.
- **Reusable Artifacts:** Saved scaler and categorical encoders.
- **Example Transactions:** Uses dataset records to populate sample inputs.
- **Threshold-Based Classification:** Converts estimated probability into a predicted class.

---

## Model Architecture

FraudGuard AI uses a feed-forward Artificial Neural Network with three hidden layers.

<details>
<summary><strong>View complete neural network architecture</strong></summary>

```mermaid
flowchart TD
    A["Input Layer<br/>8 Features"] --> B["Dense Layer<br/>64 Neurons - ReLU"]
    B --> C["Dropout<br/>0.3"]
    C --> D["Dense Layer<br/>32 Neurons - ReLU"]
    D --> E["Dropout<br/>0.2"]
    E --> F["Dense Layer<br/>16 Neurons - ReLU"]
    F --> G["Output Layer<br/>1 Neuron - Sigmoid"]
    G --> H["Fraud Probability"]

    H --> I{"Probability > 0.5?"}
    I -->|Yes| J["Predicted Fraud"]
    I -->|No| K["Predicted Non-Fraud"]

    style A fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style H fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    style J fill:#fee2e2,stroke:#dc2626,color:#991b1b
    style K fill:#dcfce7,stroke:#16a34a,color:#166534
```

</details>

### Layer Configuration

| Layer | Configuration | Activation |
|---|---|---|
| Input | 8 Features | — |
| Hidden 1 | 64 Neurons | ReLU |
| Dropout 1 | 0.3 | — |
| Hidden 2 | 32 Neurons | ReLU |
| Dropout 2 | 0.2 | — |
| Hidden 3 | 16 Neurons | ReLU |
| Output | 1 Neuron | Sigmoid |

### Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss Function | Binary Crossentropy |
| Epochs | 20 |
| Classification Threshold | 0.5 |
| Training Split | 80% |
| Testing Split | 20% |
| Stratification | Enabled |

**Model Input Feature Order**

```python
[
    "Amount",
    "MerchantID",
    "TransactionType",
    "Location",
    "Year",
    "Month",
    "Day",
    "Hour"
]
```

Categorical features are transformed using the fitted LabelEncoder instances from the training notebook.

---

## Dataset

The project uses `credit_card_fraud_dataset.csv`.

### Dataset Distribution

<details>
<summary><strong>Explore dataset statistics</strong></summary>

| Metric | Value |
|---|---:|
| Total Records | 100,000 |
| Non-Fraud Transactions | 99,000 |
| Fraud Transactions | 1,000 |
| Non-Fraud Percentage | 99% |
| Fraud Percentage | 1% |
| Date Range Start | October 21, 2023 |
| Date Range End | October 21, 2024 |

</details>

### Class Distribution

```mermaid
pie showData
    title Transaction Class Distribution
    "Non-Fraud (99%)" : 99000
    "Fraud (1%)" : 1000
```

### Why SMOTE?

The original dataset contains significantly fewer fraudulent transactions than legitimate ones.

SMOTE (Synthetic Minority Over-sampling Technique) is used during training to generate synthetic minority-class samples.

This helps address the imbalance without directly duplicating every minority-class observation.

**Data leakage prevention:** The dataset is split using stratified sampling before scaling and SMOTE. The scaler is fitted on training data, and SMOTE is applied only to the training partition. The test partition is kept separate from oversampling.

---

## End-to-End ML Workflow

The following diagram illustrates the training and prediction pipeline.

```mermaid
flowchart TD
    A["Credit Card Dataset"] --> B["Data Exploration"]
    B --> C["Data Preprocessing"]
    C --> D["Stratified Train-Test Split"]

    D --> E["Fit StandardScaler on Training Data"]
    E --> F["Apply SMOTE to Training Data"]
    F --> G["Train ANN Model"]

    G --> H["Evaluate on Held-Out Test Data"]
    G --> I["Save Trained Model"]
    E --> J["Save Scaler"]
    C --> K["Save Label Encoders"]

    I --> L["Streamlit Application"]
    J --> L
    K --> L

    L --> M["User Transaction Input"]
    M --> N["Feature Transformation"]
    N --> O["ANN Prediction"]
    O --> P["Fraud Probability"]
    P --> Q["Threshold-Based Classification"]

    style A fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style G fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    style L fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style Q fill:#dcfce7,stroke:#16a34a,color:#166534
```

### Prediction Logic

The model produces a probability using a sigmoid output.

\[
P(\text{Fraud}) = \sigma(z)
\]

The classification rule is:

\[
\hat{y} =
\begin{cases}
1 & \text{if } P(\text{Fraud}) > 0.5\\
0 & \text{otherwise}
\end{cases}
\]

The threshold is configurable in principle, but the current documented application uses 0.5.

---

## Technology Stack

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,tensorflow,sklearn,numpy,pandas,git,github,vscode&perline=8" alt="Technology Stack"/>
</p>

| Technology | Purpose |
|---|---|
| Python | Core programming |
| TensorFlow | Deep learning framework |
| Keras | ANN implementation |
| Scikit-learn | Preprocessing and train-test split |
| Imbalanced-learn | SMOTE |
| NumPy | Numerical computation |
| Pandas | Dataset processing |
| Streamlit | Interactive web interface |
| Pickle | Saving preprocessing artifacts |

---

## Application Screenshots

<p align="center">
  <strong>FraudGuard AI Dashboard Preview</strong>
</p>

<p align="center">
  <img src="assets/fraudguard-dashboard.png" width="100%" alt="FraudGuard AI Dashboard"/>
</p>

<p align="center">
  <i>Add an actual screenshot of appann.py here.</i>
</p>

<details>
<summary><strong>More application screenshots</strong></summary>

<p align="center">
  <img src="assets/fraudguard-input.png" width="85%" alt="Transaction Input Interface"/>
  <br/>
  <sub>Transaction input interface</sub>
</p>

<p align="center">
  <img src="assets/fraudguard-prediction.png" width="85%" alt="Fraud Prediction Results"/>
  <br/>
  <sub>Prediction result interface</sub>
</p>

</details>

---

## Project Structure

```text
Credit-Card-Fraud-Prediction-ANN-/
│
├── appann.py
│
├── fraud_model.keras
├── scaler.pkl
├── label_encoders.pkl
│
├── credit_card_fraud_dataset.csv
│
├── requirements.txt
│
├── README.md
│
└── assets/
    ├── fraudguard-dashboard.png
    ├── fraudguard-input.png
    └── fraudguard-prediction.png
```

The `assets/` folder is for README screenshots and should be created if it does not already exist.

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/mkumar2177/Credit-Card-Fraud-Prediction-ANN-.git

cd Credit-Card-Fraud-Prediction-ANN-
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run appann.py
```

The application will start on the local Streamlit server.

Open the local URL displayed in your terminal.

### Requirements

- Python 3.13 as specified for the project's pinned environment.
- TensorFlow-compatible installation.
- All required model and preprocessing artifacts.
- Dataset CSV for dataset insights and sample inputs.

**Required artifacts:**

```text
fraud_model.keras
scaler.pkl
label_encoders.pkl
credit_card_fraud_dataset.csv
```

The application does not retrain the model at startup. It loads the saved model and preprocessing artifacts. If an artifact is missing or incompatible, the application reports an error.

---

## Model Training & Artifact Generation

The training notebook is the source of truth for generating the model artifacts.

The training process includes:

1. Load the original transaction dataset.
2. Perform data preprocessing.
3. Apply stratified train-test splitting.
4. Fit StandardScaler on training data.
5. Apply SMOTE only to the training partition.
6. Train the ANN using TensorFlow/Keras.
7. Evaluate the model on held-out test data.
8. Export the trained model and preprocessing artifacts.

| Artifact | Description |
|---|---|
| `fraud_model.keras` | Trained ANN model |
| `scaler.pkl` | Fitted StandardScaler |
| `label_encoders.pkl` | Fitted categorical encoders |

All preprocessing must use the same feature order and fitted transformations used during training.

---

## Model Evaluation & Limitations

Fraud detection is an imbalanced classification problem. Accuracy alone is not sufficient to assess model quality.

Useful evaluation metrics include:

| Metric | Purpose |
|---|---|
| Precision | How many predicted fraud cases were actually fraud |
| Recall | How many actual fraud cases were identified |
| F1-Score | Balance between precision and recall |
| ROC-AUC | Ranking performance across classification thresholds |
| PR-AUC | Precision-recall performance for minority-class detection |
| Confusion Matrix | Breakdown of correct and incorrect predictions |

**Evaluation status:** The dataset distribution and training configuration are documented here. Actual test-set performance metrics have not been supplied, so no accuracy, precision, recall or F1-score claims are made.

### Current Limitations

- The model depends on the quality and representativeness of its training dataset.
- Probability estimates are not necessarily calibrated.
- A 0.5 classification threshold may not be optimal for real-world fraud detection.
- Label encoding can impose arbitrary numeric relationships between categorical values.
- The application is experimental and is not connected to a live banking transaction system.
- No automated transaction blocking or financial authorization is performed.

---

## Future Improvements

- [ ] Add a comprehensive model evaluation dashboard.
- [ ] Optimize the decision threshold using precision-recall analysis.
- [ ] Add precision, recall, F1-score and PR-AUC reporting.
- [ ] Implement probability calibration.
- [ ] Add SHAP-based explainability after validating compatibility with the ANN.
- [ ] Improve transaction visualization and analytics.
- [ ] Add model monitoring and data drift detection.
- [ ] Deploy the application with a production-ready configuration.
- [ ] Add automated testing for preprocessing and inference.

---

## Connect With Me

<p align="center">
  <strong>Mohd Khalid Umar | mk umar</strong>
  <br/>
  B.Tech – Information Technology
  <br/>
  Data Science • Machine Learning • Deep Learning • Artificial Intelligence
</p>

<p align="center">
  <a href="https://github.com/mkumar2177">
    <img src="https://img.shields.io/badge/GitHub-mkumar2177-181717?style=for-the-badge&logo=github"/>
  </a>
  <a href="https://mkumar2177-portfolio.vercel.app/">
    <img src="https://img.shields.io/badge/Portfolio-Visit_Website-2563EB?style=for-the-badge&logo=vercel"/>
  </a>
  <a href="https://github.com/mkumar2177/Credit-Card-Fraud-Prediction-ANN-/issues">
    <img src="https://img.shields.io/badge/Feedback-GitHub_Issues-0F766E?style=for-the-badge&logo=github"/>
  </a>
</p>

---

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:2563EB,100:0F172A&height=120&section=footer" width="100%" alt="Footer"/>
</p>

<p align="center">
  <strong>Built with Python, Deep Learning & Streamlit</strong>
  <br/>
  <sub>Designed and developed by Mohd Khalid Umar (mk umar)</sub>
</p>
