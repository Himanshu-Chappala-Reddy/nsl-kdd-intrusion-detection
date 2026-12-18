
from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_train_test
from src.preprocessing import prepare_dataset
from src.features import FEATURE_NAMES


MODEL_PATH = PROJECT_ROOT / "models" / "intrusion_detector.pkl"
METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "model_comparison.json"
CONFUSION_PATH = PROJECT_ROOT / "results" / "figures" / "confusion_matrix.png"

CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]

st.set_page_config(
    page_title="NSL-KDD Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Network Intrusion Detection System")
st.caption("Machine Learning-based Cybersecurity | NSL-KDD Dataset")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    train_df, test_df = load_train_test()
    return prepare_dataset(train_df), prepare_dataset(test_df)


if not MODEL_PATH.exists():
    st.error("Model not found. Run: python -m src.train")
    st.stop()

model = load_model()
train_df, test_df = load_data()

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select a page",
    ["Overview", "Model Performance", "Attack Analysis", "Live Prediction"],
)

# Overview
if page == "Overview":
    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Records", f"{len(train_df):,}")
    col2.metric("Testing Records", f"{len(test_df):,}")
    col3.metric("Input Features", "41")

    st.markdown("""
    This project uses machine learning to classify network traffic
    into five categories:

    - **Normal:** Legitimate network activity.
    - **DoS:** Denial of Service attacks.
    - **Probe:** Scanning and reconnaissance.
    - **R2L:** Remote-to-Local attacks.
    - **U2R:** User-to-Root privilege escalation attacks.

    Models evaluated: Decision Tree and Random Forest.
    """)

    st.subheader("Training Dataset Distribution")

    distribution = train_df["attack_category"].value_counts()

    fig, ax = plt.subplots(figsize=(9, 4))
    distribution.plot(kind="bar", ax=ax)
    ax.set_xlabel("Attack Category")
    ax.set_ylabel("Number of Records")
    ax.set_title("Training Data Distribution")
    plt.xticks(rotation=0)
    st.pyplot(fig)
    plt.close(fig)


# Model Performance
elif page == "Model Performance":
    st.header("Model Performance")

    if METRICS_PATH.exists():
        import json

        with open(METRICS_PATH, "r", encoding="utf-8") as file:
            metrics = json.load(file)

        decision_tree = metrics["Decision Tree"]
        random_forest = metrics["Random Forest"]

        col1, col2 = st.columns(2)

        col1.metric(
            "Random Forest Accuracy",
            f"{random_forest['accuracy']:.2%}",
        )

        col2.metric(
            "Random Forest Macro F1",
            f"{random_forest['macro_f1']:.2%}",
        )

        comparison = pd.DataFrame({
            "Model": ["Decision Tree", "Random Forest"],
            "Accuracy": [
                decision_tree["accuracy"],
                random_forest["accuracy"],
            ],
            "Macro F1": [
                decision_tree["macro_f1"],
                random_forest["macro_f1"],
            ],
        })

        st.subheader("Model Comparison")
        st.dataframe(comparison, use_container_width=True)

    if CONFUSION_PATH.exists():
        st.subheader("Confusion Matrix")
        st.image(str(CONFUSION_PATH), use_container_width=True)

    st.info(
        "Performance is measured on the official NSL-KDD test split. "
        "Rare attack categories remain challenging to detect."
    )


# Attack Analysis
elif page == "Attack Analysis":
    st.header("Attack Category Analysis")

    distribution = test_df["attack_category"].value_counts()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Testing Data Distribution")
        st.bar_chart(distribution)

    with col2:
        st.subheader("Attack Category Percentages")
        st.dataframe(
            (distribution / distribution.sum() * 100)
            .round(2)
            .rename("Percentage"),
            use_container_width=True,
        )

    st.warning(
        "The dataset is imbalanced. R2L and U2R have very few "
        "training examples, which affects model recall."
    )


# Live Prediction
elif page == "Live Prediction":
    st.header("Predict Network Traffic")

    st.write(
        "Enter the 41 NSL-KDD network traffic features below."
    )

    with st.form("prediction_form"):

        st.subheader("Connection Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            protocol_type = st.selectbox(
                "Protocol Type",
                ["tcp", "udp", "icmp"],
            )

        with col2:
            service = st.selectbox(
                "Service",
                [
                    "http", "private", "domain_u", "smtp",
                    "ftp_data", "ftp", "eco_i", "other",
                    "telnet", "ecr_i", "IRC", "X11",
                    "finger", "pop_3", "auth", "Z39_50",
                    "uucp", "courier", "csnet_ns", "time",
                ],
            )

        with col3:
            flag = st.selectbox(
                "Connection Flag",
                [
                    "SF", "S0", "REJ", "RSTR", "RSTO",
                    "S1", "S2", "S3", "OTH", "SH",
                ],
            )

        st.subheader("Numerical Traffic Features")

        numeric_defaults = {
            "duration": 0,
            "src_bytes": 181,
            "dst_bytes": 5450,
            "land": 0,
            "wrong_fragment": 0,
            "urgent": 0,
            "hot": 0,
            "num_failed_logins": 0,
            "logged_in": 1,
            "num_compromised": 0,
            "root_shell": 0,
            "su_attempted": 0,
            "num_root": 0,
            "num_file_creations": 0,
            "num_shells": 0,
            "num_access_files": 0,
            "num_outbound_cmds": 0,
            "is_host_login": 0,
            "is_guest_login": 0,
            "count": 1,
            "srv_count": 1,
            "serror_rate": 0.0,
            "srv_serror_rate": 0.0,
            "rerror_rate": 0.0,
            "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0,
            "diff_srv_rate": 0.0,
            "srv_diff_host_rate": 0.0,
            "dst_host_count": 1,
            "dst_host_srv_count": 1,
            "dst_host_same_srv_rate": 1.0,
            "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.0,
            "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0,
            "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0,
            "dst_host_srv_rerror_rate": 0.0,
        }

        numeric_values = {}

        for feature in [
            name for name in FEATURE_NAMES[:41]
            if name not in CATEGORICAL_FEATURES
        ]:
            numeric_values[feature] = st.number_input(
                feature,
                value=float(numeric_defaults[feature]),
                min_value=0.0,
            )

        submitted = st.form_submit_button("Predict Traffic")

    if submitted:
        features = {
            "protocol_type": protocol_type,
            "service": service,
            "flag": flag,
            **numeric_values,
        }

        input_df = pd.DataFrame(
            [features],
            columns=FEATURE_NAMES[:41],
        )

        prediction = model.predict(input_df)[0]

        if prediction == "Normal":
            st.success("Prediction: Normal Traffic")
        else:
            st.error(f"Potential Intrusion Detected: {prediction}")

        st.write("Predicted Category:", prediction)
