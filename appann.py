
from pathlib import Path
from datetime import date
import pickle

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
DATASET_PATH = BASE_DIR / "credit_card_fraud_dataset.csv"

FEATURES = [
    "Amount",
    "MerchantID",
    "TransactionType",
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

    scaler_features = list(getattr(scaler, "feature_names_in_", []))
    if scaler_features and scaler_features != FEATURES:
        raise ValueError(
            "The scaler feature order does not match the notebook training pipeline."
        )

    model_input_shape = model.input_shape
    if isinstance(model_input_shape, list) or model_input_shape[-1] != len(FEATURES):
        raise ValueError("The ANN input shape does not match the expected features.")

    model_output_shape = model.output_shape
    if isinstance(model_output_shape, list) or model_output_shape[-1] != 1:
        raise ValueError("The ANN must return one fraud probability per transaction.")

    if not all(hasattr(encoders[key], "classes_") for key in required_keys):
        raise ValueError("Each saved label encoder must be fitted before use.")

    return model, scaler, encoders


def get_encoder_options(encoder):
    return [str(value) for value in encoder.classes_]


@st.cache_data(show_spinner=False)
def load_dataset():
    """Load the project dataset for verified insights and example inputs."""

    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH.name}")

    dataset = pd.read_csv(DATASET_PATH)
    required_columns = {
        "TransactionDate",
        "Amount",
        "MerchantID",
        "TransactionType",
        "Location",
        "IsFraud",
    }
    missing_columns = required_columns.difference(dataset.columns)
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    return dataset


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

    st.subheader("Dataset at a glance")
    try:
        dataset = load_dataset()
        transaction_dates = pd.to_datetime(
            dataset["TransactionDate"], errors="coerce"
        )
        class_counts = dataset["IsFraud"].value_counts()
        fraud_count = int(class_counts.get(1, 0))
        transaction_count = len(dataset)
        metrics = st.columns(3)
        metrics[0].metric("Transactions", f"{transaction_count:,}")
        metrics[1].metric("Fraud records", f"{fraud_count:,}")
        metrics[2].metric(
            "Fraud share",
            f"{fraud_count / transaction_count:.2%}" if transaction_count else "N/A",
        )
        valid_dates = transaction_dates.dropna()
        if not valid_dates.empty:
            st.caption(
                "Dataset date range: "
                f"{valid_dates.min():%b %d, %Y} – {valid_dates.max():%b %d, %Y}"
            )
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.warning(f"Dataset insights are unavailable: {exc}")

    st.subheader("How it works")
    steps = st.columns(3)
    steps[0].markdown(
        "**01 · Enter**\n\nProvide the transaction amount, merchant, type, location and time."
    )
    steps[1].markdown(
        "**02 · Analyze**\n\nSaved label encoders and scaler prepare inputs for the ANN."
    )
    steps[2].markdown(
        "**03 · Review**\n\nReview the model probability and threshold-based estimate."
    )

    st.info(
        "Predictions are machine-learning estimates, not guaranteed fraud "
        "determinations. Do not use them as the sole basis for payment decisions."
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

    st.subheader("Transaction details")
    st.caption(
        "Complete the fields below. Categories are limited to values seen by the "
        "saved training encoders."
    )

    default_values = {
        "transaction_amount": 1000.0,
        "merchant_id": 1,
        "transaction_type": transaction_options[0],
        "location": location_options[0],
        "transaction_date": date.today(),
        "transaction_hour": 12,
    }
    for key, value in default_values.items():
        st.session_state.setdefault(key, value)

    sample_col, reset_col = st.columns(2)
    with sample_col:
        if st.button("Load dataset example", width="stretch"):
            try:
                example = load_dataset().iloc[0]
                example_date = pd.to_datetime(example["TransactionDate"])
                st.session_state.update({
                    "transaction_amount": float(example["Amount"]),
                    "merchant_id": int(example["MerchantID"]),
                    "transaction_type": str(example["TransactionType"]),
                    "location": str(example["Location"]),
                    "transaction_date": example_date.date(),
                    "transaction_hour": int(example_date.hour),
                })
                st.rerun()
            except (
                IndexError,
                OSError,
                TypeError,
                ValueError,
                pd.errors.ParserError,
            ) as exc:
                st.error(f"Could not load a dataset example: {exc}")
    with reset_col:
        if st.button("Reset inputs", width="stretch"):
            st.session_state.update(default_values)
            st.rerun()

    with st.form("transaction_form"):
        left, right = st.columns(2)

        with left:
            amount = st.number_input(
                "Transaction Amount",
                min_value=0.01,
                step=100.0,
                format="%.2f",
                key="transaction_amount",
            )

            merchant = st.number_input(
                "Merchant ID",
                min_value=1,
                step=1,
                key="merchant_id",
            )

            transaction_type = st.selectbox(
                "Transaction Type",
                transaction_options,
                key="transaction_type",
            )

            location = st.selectbox(
                "Transaction Location",
                location_options,
                key="location",
            )

        with right:
            transaction_date = st.date_input(
                "Transaction Date",
                min_value=date(2000, 1, 1),
                max_value=date(2100, 12, 31),
                key="transaction_date",
            )

            hour = st.slider(
                "Transaction Hour",
                min_value=0,
                max_value=23,
                format="%d:00",
                key="transaction_hour",
            )

            st.caption("Hour uses the 24-hour clock.")

        submitted = st.form_submit_button(
            "Analyze Transaction",
            width="stretch",
        )

    if submitted:
        try:
            if not np.isfinite(amount) or amount <= 0:
                raise ValueError("Transaction amount must be greater than zero.")
            if not np.isfinite(merchant) or merchant < 1:
                raise ValueError("Merchant ID must be a positive whole number.")
            if not float(merchant).is_integer():
                raise ValueError("Merchant ID must be a whole number.")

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

            input_frame = pd.DataFrame([input_values], columns=FEATURES)

            if input_frame.shape[1] != int(scaler.n_features_in_):
                raise ValueError(
                    f"Input has {input_frame.shape[1]} features, "
                    f"but scaler expects {scaler.n_features_in_}."
                )

            with st.spinner("Analyzing transaction..."):
                scaled_input = scaler.transform(input_frame)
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

            is_fraud = probability > 0.5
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
                st.metric(
                    "Model confidence (top-class score)",
                    f"{confidence * 100:.2f}%",
                )

            st.progress(probability)
            st.caption(
                f"Fraud probability: {probability * 100:.2f}% "
                "· Decision rule: fraud probability > 50%"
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
                "The notebook does not calibrate probabilities or provide feature-level "
                "explanations. This estimate is not a guaranteed fraud determination "
                "and should not be the sole basis for blocking a payment."
            )

        except (ValueError, TypeError, IndexError) as exc:
            st.error("Unable to analyze this transaction.")
            st.warning(str(exc))
        except Exception as exc:
            st.error("The trained model could not analyze this transaction.")
            st.exception(exc)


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
            st.metric("Algorithm", "Artificial Neural Network")

        with col2:
            st.metric("Input Features", int(scaler.n_features_in_))

        with col3:
            st.metric("Categorical Encoders", len(encoders))

        st.subheader("Preprocessing pipeline")
        st.write("**Feature scaling:** Saved StandardScaler")
        st.write("**Categorical encoding:** Saved LabelEncoders")
        st.write("**Target labels:** 0 = non-fraud; 1 = fraud")
        st.write("**Output:** Sigmoid fraud probability")
        st.write("**Decision rule:** Fraud when probability is greater than 0.5")
        architecture = []
        for layer in model.layers:
            if hasattr(layer, "units"):
                architecture.append(
                    f"{layer.units} {getattr(layer.activation, '__name__', 'activation')}"
                )
            elif hasattr(layer, "rate"):
                architecture.append(f"Dropout {layer.rate:g}")
        st.write(
            "**Architecture:** "
            + " → ".join(architecture)
        )

        st.subheader("Input feature order")
        st.dataframe(
            pd.DataFrame({
                "Position": range(1, len(FEATURES) + 1),
                "Feature": FEATURES,
            }),
            width="stretch",
            hide_index=True,
        )

        st.subheader("Available categories")

        category_col1, category_col2 = st.columns(2)

        with category_col1:
            st.write("**Transaction types**")
            st.write(get_encoder_options(encoders["TransactionType"]))

        with category_col2:
            st.write("**Locations**")
            st.write(get_encoder_options(encoders["Location"]))

        try:
            dataset = load_dataset()
            fraud_counts = dataset["IsFraud"].value_counts()
            transaction_count = len(dataset)
            fraud_count = int(fraud_counts.get(1, 0))
            st.subheader("Source dataset")
            st.write(
                f"{transaction_count:,} records; "
                f"{fraud_count:,} labeled fraud "
                f"({fraud_count / transaction_count:.2%})."
                if transaction_count
                else "The dataset contains no records."
            )
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            st.warning(f"Dataset details are unavailable: {exc}")

        st.info(
            "Model scores are not calibrated and cannot guarantee whether a "
            "transaction is fraudulent."
        )
