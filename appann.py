
from pathlib import Path
from datetime import date
import pickle
import warnings

import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="FraudGuard AI | Transaction Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "fraud_model.keras"
SCALER_PATH = BASE_DIR / "scaler.pkl"
ENCODER_PATH = BASE_DIR / "label_encoders.pkl"

FEATURES = [
    "Amount",
    "Merchant ID",
    "Transaction Type",
    "Location",
    "Year",
    "Month",
    "Day",
    "Hour",
]

# --------------------------------------------------
# PROFESSIONAL UI
# --------------------------------------------------
st.markdown("""
<style>
    :root {
        --navy: #101b2d;
        --blue: #2563eb;
        --light-blue: #eff6ff;
        --border: #dce5f1;
        --text: #172033;
        --muted: #64748b;
    }

    .stApp {
        background: #f5f8fd;
        color: var(--text);
    }

    [data-testid="stSidebar"] {
        background: #101b2d;
        border-right: 1px solid #26364d;
    }

    [data-testid="stSidebar"] * {
        color: #f8fafc !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: #1b2b43;
        border: 1px solid #31435d;
        border-radius: 10px;
        padding: 10px 13px;
        margin-bottom: 8px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: #263d5d;
    }

    .brand {
        font-size: 27px;
        font-weight: 800;
        letter-spacing: -1px;
        margin: 12px 0 2px;
    }

    .brand-sub {
        color: #9bb8e6 !important;
        font-size: 11px;
        letter-spacing: 2px;
        margin-bottom: 28px;
    }

    .hero {
        background: linear-gradient(120deg, #101b2d, #1d3d68);
        color: white;
        padding: 35px;
        border-radius: 18px;
        margin-bottom: 24px;
        border: 1px solid #29466c;
    }

    .hero h1 {
        color: white;
        font-size: clamp(28px, 4vw, 42px);
        margin: 8px 0;
    }

    .hero p {
        color: #dbeafe;
        font-size: 16px;
        margin-bottom: 0;
    }

    .eyebrow {
        color: #93c5fd;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 2px;
    }

    .panel {
        background: white;
        border: 1px solid var(--border);
        border-radius: 15px;
        padding: 22px;
        margin-bottom: 18px;
        box-shadow: 0 5px 18px rgba(15, 35, 65, 0.035);
    }

    .panel h3 {
        color: var(--text);
        margin-top: 0;
    }

    .muted {
        color: var(--muted);
        font-size: 14px;
    }

    .stButton > button {
        background: var(--blue);
        color: white;
        border: 1px solid var(--blue);
        border-radius: 10px;
        min-height: 46px;
        font-weight: 700;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        background: #1d4ed8;
        border-color: #1d4ed8;
        color: white;
        transform: translateY(-1px);
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--border);
        padding: 17px;
        border-radius: 13px;
    }

    div[data-testid="stMetricLabel"] {
        color: var(--muted);
    }

    input, textarea, [data-baseweb="select"] > div {
        border-radius: 9px !important;
    }

    .result-safe {
        background: #ecfdf5;
        border: 1px solid #a7f3d0;
        color: #065f46;
        padding: 20px;
        border-radius: 13px;
        font-weight: 700;
        font-size: 20px;
    }

    .result-risk {
        background: #fff1f2;
        border: 1px solid #fecdd3;
        color: #9f1239;
        padding: 20px;
        border-radius: 13px;
        font-weight: 700;
        font-size: 20px;
    }

    @media (max-width: 768px) {
        .hero {
            padding: 23px;
        }
        .panel {
            padding: 16px;
        }
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------
@st.cache_resource(show_spinner="Loading trained fraud detection model...")
def load_artifacts():
    """Load trusted local model artifacts once per Streamlit session."""

    missing = [
        path.name for path in
        (MODEL_PATH, SCALER_PATH, ENCODER_PATH)
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing model files: " + ", ".join(missing)
        )

    # Only load pickle files from a trusted source.
    with open(SCALER_PATH, "rb") as file:
        scaler = pickle.load(file)

    with open(ENCODER_PATH, "rb") as file:
        encoders = pickle.load(file)

    # Import TensorFlow only when the model file exists.
    from tensorflow.keras.models import load_model

    model = load_model(MODEL_PATH, compile=False)

    required_keys = {"TransactionType", "Location"}
    if not isinstance(encoders, dict):
        raise ValueError("label_encoders.pkl must contain a dictionary.")

    missing_keys = required_keys.difference(encoders.keys())
    if missing_keys:
        raise ValueError(
            f"Missing encoder keys: {', '.join(sorted(missing_keys))}"
        )

    if not hasattr(scaler, "n_features_in_"):
        raise ValueError("The scaler does not expose its expected feature count.")

    if int(scaler.n_features_in_) != len(FEATURES):
        raise ValueError(
            f"Scaler expects {scaler.n_features_in_} features, "
            f"but this app supplies {len(FEATURES)}."
        )

    return model, scaler, encoders


@st.cache_data(show_spinner=False)
def get_encoder_options(encoder):
    return [str(value) for value in encoder.classes_]


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand">FraudGuard AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="brand-sub">AI TRANSACTION SECURITY</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("### NAVIGATION")

    page = st.radio(
        "Navigate",
        ["Overview", "Analyze Transaction", "Model Information"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### SYSTEM STATUS")

    missing_files = [
        path.name for path in (MODEL_PATH, SCALER_PATH, ENCODER_PATH)
        if not path.is_file()
    ]

    if missing_files:
        st.error("Model artifacts missing")
        st.caption("Required files: " + ", ".join(missing_files))
    else:
        st.success("Model files detected")

    st.markdown("---")
    st.caption("FraudGuard AI · Machine Learning Project")


# --------------------------------------------------
# LOAD MODEL SAFELY
# --------------------------------------------------
model = scaler = encoders = None
load_error = None

try:
    model, scaler, encoders = load_artifacts()
except Exception as exc:
    load_error = str(exc)


# --------------------------------------------------
# REUSABLE HERO
# --------------------------------------------------
def render_hero(title, description):
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">AI-POWERED TRANSACTION SECURITY</div>
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------
if page == "Overview":
    render_hero(
        "Credit Card Fraud Detection",
        "Analyze transaction patterns using a trained Artificial Neural Network.",
    )

    st.subheader("Platform Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Detection Engine", "ANN")

    with col2:
        st.metric("Input Features", len(FEATURES))

    with col3:
        st.metric(
            "Model Status",
            "Ready" if model is not None else "Unavailable",
        )

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("How FraudGuard works")

    steps = st.columns(3)

    with steps[0]:
        st.markdown("### 01 · Enter")
        st.write("Provide the transaction amount, merchant, type, location and time.")

    with steps[1]:
        st.markdown("### 02 · Analyze")
        st.write("The trained preprocessing pipeline scales the input features.")

    with steps[2]:
        st.markdown("### 03 · Review")
        st.write("The neural network returns a fraud probability for review.")

    st.markdown("</div>", unsafe_allow_html=True)

    st.info(
        "This application is a machine-learning demonstration. "
        "Its output is not a guarantee that a transaction is safe or fraudulent."
    )

    if load_error:
        st.error("Model setup issue")
        st.code(load_error)
        st.caption(
            "Place the required trained artifacts in the same folder as appann.py."
        )


# --------------------------------------------------
# TRANSACTION ANALYSIS
# --------------------------------------------------
elif page == "Analyze Transaction":
    render_hero(
        "Analyze a Transaction",
        "Enter transaction details to evaluate the model's prediction.",
    )

    if load_error:
        st.error("Prediction is currently unavailable because the model artifacts could not be loaded.")
        st.code(load_error)
        st.warning(
            "No simulated prediction will be shown. Fix the missing or incompatible "
            "model files before using this page."
        )
        st.stop()

    transaction_encoder = encoders["TransactionType"]
    location_encoder = encoders["Location"]

    transaction_options = get_encoder_options(transaction_encoder)
    location_options = get_encoder_options(location_encoder)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Transaction details")
    st.caption("Complete all fields. The values will be processed by the saved scaler.")

    with st.form("transaction_form"):
        left, right = st.columns(2)

        with left:
            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=1000.0,
                step=100.0,
                format="%.2f",
            )

            merchant = st.number_input(
                "Merchant ID",
                min_value=1,
                value=1001,
                step=1,
            )

            transaction_type = st.selectbox(
                "Transaction Type",
                transaction_options,
            )

            location = st.selectbox(
                "Transaction Location",
                location_options,
            )

        with right:
            transaction_date = st.date_input(
                "Transaction Date",
                value=date.today(),
                min_value=date(2000, 1, 1),
                max_value=date(2100, 12, 31),
            )

            hour = st.slider(
                "Transaction Hour",
                min_value=0,
                max_value=23,
                value=12,
                format="%d:00",
            )

            st.caption("Hour uses the 24-hour clock.")

        submitted = st.form_submit_button(
            "Analyze Transaction",
            use_container_width=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

    if submitted:
        try:
            # Encode categories using the original fitted encoders.
            encoded_type = transaction_encoder.transform([transaction_type])[0]
            encoded_location = location_encoder.transform([location])[0]

            input_values = [
                float(amount),
                float(merchant),
                float(encoded_type),
                float(encoded_location),
                float(transaction_date.year),
                float(transaction_date.month),
                float(transaction_date.day),
                float(hour),
            ]

            input_array = np.asarray([input_values], dtype=np.float64)

            if input_array.shape[1] != int(scaler.n_features_in_):
                raise ValueError(
                    f"Input has {input_array.shape[1]} features, "
                    f"but scaler expects {scaler.n_features_in_}."
                )

            with st.spinner("Analyzing transaction..."):
                scaled_input = scaler.transform(input_array)
                raw_output = np.asarray(
                    model.predict(scaled_input, verbose=0)
                ).reshape(-1)

            if raw_output.size == 0 or not np.isfinite(raw_output[0]):
                raise ValueError("The model returned an invalid prediction.")

            probability = float(raw_output[0])

            if not 0.0 <= probability <= 1.0:
                raise ValueError(
                    "Model output is outside the 0–1 probability range. "
                    "Confirm that the saved model uses a sigmoid output."
                )

            is_fraud = probability >= 0.5
            confidence = probability if is_fraud else 1.0 - probability

            st.markdown("---")
            st.subheader("Analysis result")

            result_col, confidence_col = st.columns(2)

            with result_col:
                if is_fraud:
                    st.markdown(
                        '<div class="result-risk">Potential Fraud Detected</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div class="result-safe">No Fraud Signal Detected</div>',
                        unsafe_allow_html=True,
                    )

            with confidence_col:
                st.metric("Model confidence", f"{confidence * 100:.2f}%")

            st.progress(probability)
            st.caption(
                f"Fraud probability: {probability * 100:.2f}% "
                f"· Decision threshold: 50%"
            )

            if is_fraud:
                st.error(
                    "Review this transaction carefully. Consider additional "
                    "verification before taking action."
                )
            else:
                st.success(
                    "The model did not flag this transaction as potentially fraudulent. "
                    "This does not guarantee that it is safe."
                )

            st.caption(
                "This result is generated by the saved model. It is not financial "
                "advice and should not be used as the only basis for blocking a payment."
            )

        except Exception as exc:
            st.error("Unable to analyze this transaction.")
            st.code(str(exc))


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------
elif page == "Model Information":
    render_hero(
        "Model Information",
        "Technical overview of the trained fraud detection pipeline.",
    )

    if load_error:
        st.error("Model artifacts could not be loaded.")
        st.code(load_error)

        st.markdown("""
        **Required files**

        - `fraud_model.keras`
        - `scaler.pkl`
        - `label_encoders.pkl`

        Keep these files in the same directory as `appann.py`.
        """)
    else:
        st.success("All model artifacts loaded successfully.")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Algorithm", "ANN")

        with col2:
            st.metric("Input Features", int(scaler.n_features_in_))

        with col3:
            st.metric("Categorical Encoders", len(encoders))

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Preprocessing pipeline")
        st.write("**Model:** Trained Keras neural network")
        st.write("**Scaler:** Saved preprocessing scaler")
        st.write("**Categorical encoding:** Saved label encoders")
        st.write("**Output:** Fraud probability between 0 and 1")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Input feature order")
        st.dataframe(
            pd.DataFrame({
                "Position": range(1, len(FEATURES) + 1),
                "Feature": FEATURES,
            }),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Available categories")

        category_col1, category_col2 = st.columns(2)

        with category_col1:
            st.write("**Transaction types**")
            st.write(get_encoder_options(encoders["TransactionType"]))

        with category_col2:
            st.write("**Locations**")
            st.write(get_encoder_options(encoders["Location"]))

        st.markdown("</div>", unsafe_allow_html=True)
