
from pathlib import Path
import pickle
from datetime import date, time

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="FraudGuard AI | Transaction Security",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent


# =========================================================
# PROFESSIONAL UI THEME
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --blue: #2563EB;
    --blue-dark: #1D4ED8;
    --navy: #101827;
    --navy-light: #172338;
    --white: #FFFFFF;
    --background: #F4F7FC;
    --text: #111827;
    --muted: #64748B;
    --border: #E2E8F0;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--text);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101827 0%, #172338 100%);
    border-right: 1px solid #26364D;
}

[data-testid="stSidebar"] * {
    color: #E8EEF8 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: #1B2A40;
    border: 1px solid #30415A;
    border-radius: 10px;
    padding: 11px 13px;
    margin-bottom: 8px;
    transition: 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #263D5E;
    border-color: #3B82F6;
}

/* Main headings */
h1, h2, h3 {
    color: #111827 !important;
    font-weight: 800 !important;
    letter-spacing: -0.5px;
}

p, label {
    color: #334155;
}

/* Hero section */
.hero {
    background: linear-gradient(115deg, #101827, #1E3A5F);
    border: 1px solid #263E60;
    border-radius: 20px;
    padding: 35px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: clamp(28px, 4vw, 42px);
    margin-bottom: 10px;
}

.hero p {
    color: #D5E3F7;
    font-size: 15px;
    line-height: 1.7;
}

.eyebrow {
    color: #93C5FD;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
}

/* Cards */
.info-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 22px;
    min-height: 135px;
    margin-bottom: 15px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.035);
}

.info-card h3 {
    font-size: 17px;
    margin-bottom: 10px;
}

.info-card p {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.6;
}

.metric-value {
    font-size: 28px;
    font-weight: 800;
    color: #1D4ED8;
}

/* Form */
[data-testid="stForm"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 24px;
}

/* Inputs */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stDateInput input,
.stTimeInput input {
    border-radius: 9px !important;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background: #2563EB;
    color: white;
    border: 1px solid #2563EB;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #1D4ED8;
    border-color: #1D4ED8;
    color: white;
    transform: translateY(-1px);
}

/* Result */
.result-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 25px;
    margin-top: 20px;
}

.result-fraud {
    border-left: 5px solid #DC2626;
}

.result-safe {
    border-left: 5px solid #16A34A;
}

.small-muted {
    color: #64748B;
    font-size: 13px;
}

hr {
    border-color: #E2E8F0;
}

/* Responsive */
@media (max-width: 768px) {
    .hero {
        padding: 23px;
    }

    .info-card {
        min-height: auto;
    }

    [data-testid="stForm"] {
        padding: 15px;
    }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL ARTIFACTS
# =========================================================

@st.cache_resource
def load_artifacts():
    model_path = BASE_DIR / "fraud_model.keras"
    scaler_path = BASE_DIR / "scaler.pkl"
    encoder_path = BASE_DIR / "label_encoders.pkl"

    required_files = [model_path, scaler_path, encoder_path]
    missing = [p.name for p in required_files if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing model files: " + ", ".join(missing)
        )

    model = load_model(model_path, compile=False)

    with scaler_path.open("rb") as file:
        scaler = pickle.load(file)

    with encoder_path.open("rb") as file:
        encoders = pickle.load(file)

    if "TransactionType" not in encoders:
        raise KeyError("TransactionType encoder not found.")

    if "Location" not in encoders:
        raise KeyError("Location encoder not found.")

    if getattr(scaler, "n_features_in_", 8) != 8:
        raise ValueError(
            "Scaler expects a different number of input features. "
            "Check the original training pipeline."
        )

    return model, scaler, encoders


try:
    model, scaler, encoders = load_artifacts()
    le_type = encoders["TransactionType"]
    le_location = encoders["Location"]
    artifacts_ready = True

except Exception as error:
    artifacts_ready = False
    model_error = str(error)


# =========================================================
# SESSION STATE
# =========================================================

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "total_predictions" not in st.session_state:
    st.session_state.total_predictions = 0

if "fraud_detected" not in st.session_state:
    st.session_state.fraud_detected = 0


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown("""
    <div style="padding:15px 0 25px 0;">
        <div style="font-size:28px;font-weight:800;color:white;">
            Fraud<span style="color:#60A5FA;">Guard</span>
        </div>
        <div style="font-size:11px;color:#93C5FD;letter-spacing:2px;">
            AI TRANSACTION SECURITY
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### NAVIGATION")

    page = st.radio(
        "Navigate",
        ["Overview", "Analyze Transaction", "Model Information"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("### SYSTEM STATUS")

    if artifacts_ready:
        st.success("AI model loaded")
        st.success("Preprocessing ready")
    else:
        st.error("Model configuration error")

    st.markdown("""
    <div style="margin-top:35px;font-size:12px;color:#94A3B8;">
        <b>FraudGuard AI</b><br>
        Machine Learning Security System<br>
        Built with Python & Streamlit
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# REUSABLE HERO
# =========================================================

def show_hero(title, subtitle, label="AI-POWERED TRANSACTION SECURITY"):
    st.markdown(f"""
    <div class="hero">
        <div class="eyebrow">{label}</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# OVERVIEW PAGE
# =========================================================

if page == "Overview":

    show_hero(
        "Credit Card Fraud Detection",
        "Analyze transaction patterns using an Artificial Neural Network "
        "and identify potentially fraudulent activity."
    )

    st.markdown("## Security Overview")
    st.caption("Current session statistics")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="info-card">
            <p>Transactions Analyzed</p>
            <div class="metric-value">
                {st.session_state.total_predictions}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="info-card">
            <p>Fraud Alerts</p>
            <div class="metric-value" style="color:#DC2626;">
                {st.session_state.fraud_detected}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        legitimate = (
            st.session_state.total_predictions
            - st.session_state.fraud_detected
        )

        st.markdown(f"""
        <div class="info-card">
            <p>Legitimate Predictions</p>
            <div class="metric-value" style="color:#16A34A;">
                {legitimate}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## System Capabilities")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>Neural Network Analysis</h3>
            <p>Uses a trained Artificial Neural Network to classify
            transactions based on the supplied transaction features.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h3>Transaction Preprocessing</h3>
            <p>Uses the original StandardScaler and label encoders
            to prepare inputs for the trained model.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>Fraud Probability</h3>
            <p>Displays the model's estimated fraud probability
            and its corresponding classification.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h3>Instant Analysis</h3>
            <p>Submit transaction details and receive a prediction
            without manually running a separate script.</p>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "This application is an ML demonstration tool. "
        "Its predictions are not a substitute for a bank's fraud "
        "investigation or financial decision-making process."
    )

    if st.button("Start Transaction Analysis", use_container_width=True):
        st.session_state.page_redirect = True
        st.rerun()


# =========================================================
# TRANSACTION ANALYSIS PAGE
# =========================================================

elif page == "Analyze Transaction":

    show_hero(
        "Transaction Analysis",
        "Enter the transaction details below to evaluate its "
        "potential fraud risk."
    )

    if not artifacts_ready:
        st.error("Application setup error")
        st.code(model_error)
        st.stop()

    st.markdown("## Transaction Details")
    st.caption("Provide the details required by the trained ML model.")

    with st.form("transaction_form"):

        left, right = st.columns(2)

        with left:
            amount = st.number_input(
                "Transaction Amount",
                min_value=0.01,
                value=1000.00,
                step=100.00,
                format="%.2f",
                help="Enter the transaction amount."
            )

            merchant = st.number_input(
                "Merchant ID",
                min_value=1,
                value=1001,
                step=1
            )

            transaction_type = st.selectbox(
                "Transaction Type",
                options=list(le_type.classes_)
            )

            location = st.selectbox(
                "Transaction Location",
                options=list(le_location.classes_)
            )

        with right:
            transaction_date = st.date_input(
                "Transaction Date",
                value=date.today()
            )

            transaction_time = st.time_input(
                "Transaction Time",
                value=time(12, 0)
            )

            st.markdown("""
            <div class="info-card">
                <h3>Input Security</h3>
                <p>Inputs are processed locally by the loaded
                model. This application does not connect to a
                live bank account or payment gateway.</p>
            </div>
            """, unsafe_allow_html=True)

        submitted = st.form_submit_button(
            "Analyze Transaction",
            use_container_width=True
        )

    if submitted:

        try:
            encoded_type = le_type.transform(
                [transaction_type]
            )[0]

            encoded_location = le_location.transform(
                [location]
            )[0]

            # Keep feature order identical to model training.
            input_data = np.array([[
                float(amount),
                float(merchant),
                float(encoded_type),
                float(encoded_location),
                float(transaction_date.year),
                float(transaction_date.month),
                float(transaction_date.day),
                float(transaction_time.hour)
            ]], dtype=np.float64)

            scaled_data = scaler.transform(input_data)

            raw_prediction = model.predict(
                scaled_data,
                verbose=0
            )

            fraud_probability = float(
                np.asarray(raw_prediction).reshape(-1)[0]
            )

            if not 0 <= fraud_probability <= 1:
                raise ValueError(
                    "Model output is outside the expected "
                    "probability range of 0 to 1."
                )

            is_fraud = fraud_probability >= 0.5

            st.session_state.total_predictions += 1

            if is_fraud:
                st.session_state.fraud_detected += 1

            st.session_state.prediction_result = {
                "fraud": is_fraud,
                "probability": fraud_probability,
                "amount": amount,
                "merchant": merchant,
                "type": transaction_type,
                "location": location,
                "date": transaction_date,
                "time": transaction_time
            }

        except Exception as error:
            st.error("Prediction could not be completed.")
            st.exception(error)

    # Display saved result
    result = st.session_state.prediction_result

    if result is not None:

        st.markdown("---")
        st.markdown("## Analysis Result")

        if result["fraud"]:
            st.markdown("""
            <div class="result-card result-fraud">
                <h2 style="color:#DC2626 !important;">
                    Potential Fraud Detected
                </h2>
                <p>
                    The model classified this transaction as
                    potentially fraudulent. Further verification
                    is recommended.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="result-card result-safe">
                <h2 style="color:#16A34A !important;">
                    Legitimate Transaction Classification
                </h2>
                <p>
                    The model classified this transaction as
                    legitimate. This does not guarantee that it
                    is completely risk-free.
                </p>
            </div>
            """, unsafe_allow_html=True)

        fraud_percent = result["probability"] * 100
        confidence = (
            result["probability"]
            if result["fraud"]
            else 1 - result["probability"]
        ) * 100

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Fraud Probability",
                f"{fraud_percent:.2f}%"
            )

        with col2:
            st.metric(
                "Classification Confidence",
                f"{confidence:.2f}%"
            )

        st.progress(
            min(max(result["probability"], 0.0), 1.0),
            text="Estimated fraud probability"
        )

        st.markdown("### Transaction Summary")

        summary1, summary2 = st.columns(2)

        with summary1:
            st.write("**Amount:**", f"{result['amount']:,.2f}")
            st.write("**Merchant ID:**", result["merchant"])
            st.write("**Transaction Type:**", result["type"])

        with summary2:
            st.write("**Location:**", result["location"])
            st.write("**Date:**", result["date"])
            st.write("**Time:**", result["time"].strftime("%H:%M"))

        st.caption(
            "Classification uses a 0.50 probability threshold. "
            "Model confidence is not a guarantee of prediction accuracy."
        )

        if st.button("Clear Previous Result"):
            st.session_state.prediction_result = None
            st.rerun()


# =========================================================
# MODEL INFORMATION PAGE
# =========================================================

elif page == "Model Information":

    show_hero(
        "Model Information",
        "Technical overview of the trained fraud detection pipeline."
    )

    if not artifacts_ready:
        st.error("Model artifacts could not be loaded.")
        st.code(model_error)
        st.stop()

    st.markdown("## Machine Learning Architecture")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>Algorithm</h3>
            <div class="metric-value">ANN</div>
            <p>Artificial Neural Network</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>Preprocessing</h3>
            <div class="metric-value">StandardScaler</div>
            <p>Feature standardization</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## Model Input Features")

    features = [
        "Amount",
        "Merchant ID",
        "Transaction Type",
        "Location",
        "Year",
        "Month",
        "Day",
        "Hour"
    ]

    for index, feature in enumerate(features, start=1):
        st.write(f"**{index}.** {feature}")

    st.markdown("## Model Artifacts")

    st.code("""
fraud_model.keras       # Trained ANN model
scaler.pkl              # StandardScaler
label_encoders.pkl      # Categorical encoders
app.py                  # Streamlit application
    """)

    st.info(
        "The inference pipeline uses the same feature order and "
        "preprocessing artifacts supplied with the trained model. "
        "Changing the training pipeline requires updating this "
        "application accordingly."
    )

    st.markdown("## Prediction Logic")
    st.code("""
fraud_probability = model.predict(scaled_data)[0][0]

if fraud_probability >= 0.50:
    prediction = "Potential Fraud"
else:
    prediction = "Legitimate"
    """, language="python")

    st.warning(
        "The model's real-world performance depends on its training "
        "dataset, validation results, class balance and threshold "
        "selection. This interface does not establish clinical, "
        "financial or regulatory certification."
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")
st.markdown(
    """
    <div style="text-align:center;padding:10px;color:#64748B;">
        <b>FraudGuard AI</b> · Credit Card Fraud Detection System<br>
        <span style="font-size:12px;">
            Built with Python, Streamlit, TensorFlow and Scikit-learn
        </span>
    </div>
    """,
    unsafe_allow_html=True
)
