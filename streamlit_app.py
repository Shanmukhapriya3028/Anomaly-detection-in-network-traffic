
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.express as px
import plotly.graph_objects as go


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="NetGuard | Network Anomaly Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "autoencoder_model.h5"
PICKLE_PATH = BASE_DIR / "anomaly_data.pkl"


# --------------------------------------------------
# 2. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #e5e7eb;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

h1, h2, h3 {
    color: #f8fafc;
}

.metric-card {
    background-color: #172033;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #29364d;
}

.metric-label {
    color: #94a3b8;
    font-size: 14px;
}

.metric-value {
    color: #f8fafc;
    font-size: 28px;
    font-weight: bold;
}

.normal-text {
    color: #22c55e;
    font-weight: bold;
}

.anomaly-text {
    color: #ef4444;
    font-weight: bold;
}

.small-note {
    color: #94a3b8;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. LOAD MODEL AND METADATA
# --------------------------------------------------

@st.cache_resource
def load_artifacts():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not PICKLE_PATH.exists():
        raise FileNotFoundError(
            f"Pickle file not found: {PICKLE_PATH}"
        )

    with open(PICKLE_PATH, "rb") as file:
        metadata = pickle.load(file)

    if not isinstance(metadata, dict):
        raise ValueError("Invalid pickle metadata format.")

    if "threshold" not in metadata:
        raise ValueError("Threshold not found in pickle file.")

    if "model_input_dim" not in metadata:
        raise ValueError("Model input dimension not found.")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    threshold = float(metadata["threshold"])
    input_dim = int(metadata["model_input_dim"])

    if input_dim != 10:
        raise ValueError(
            f"Expected 10 input features, but metadata contains {input_dim}."
        )

    if model.input_shape[-1] != input_dim:
        raise ValueError("Model input dimension does not match metadata.")

    if model.output_shape[-1] != input_dim:
        raise ValueError("Model output dimension does not match metadata.")

    return model, metadata


# --------------------------------------------------
# 4. SESSION STATE
# --------------------------------------------------

if "results" not in st.session_state:
    st.session_state.results = None

if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None


# --------------------------------------------------
# 5. SIDEBAR
# --------------------------------------------------

st.sidebar.title("🛡️ NETGUARD")

st.sidebar.caption(
    "AI-Powered Network Traffic Anomaly Detection"
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Upload & Detection",
        "Detection Results",
        "About Model"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    """
    **Detection Engine**

    Autoencoder Neural Network

    **Detection Method**

    Reconstruction Error

    **Classification**

    Normal / Anomaly
    """
)

st.sidebar.markdown("---")

st.sidebar.caption("NETGUARD | Machine Learning Project")


# --------------------------------------------------
# 6. LOAD ARTIFACTS
# --------------------------------------------------

try:
    model, metadata = load_artifacts()

    THRESHOLD = float(metadata["threshold"])
    INPUT_DIM = int(metadata["model_input_dim"])

except Exception as error:

    st.error(f"Unable to load model artifacts: {error}")

    st.info(
        "Check that TensorFlow is installed correctly and that "
        "both model files are in the same folder as streamlit_app.py."
    )

    st.stop()


# --------------------------------------------------
# 7. COMMON FUNCTIONS
# --------------------------------------------------

def calculate_predictions(data):

    features = data.to_numpy(dtype=np.float32)

    if not np.isfinite(features).all():
        raise ValueError(
            "The uploaded data contains missing or infinite values."
        )

    reconstructed = model.predict(
        features,
        verbose=0
    )

    reconstruction_error = np.mean(
        np.square(features - reconstructed),
        axis=1
    )

    predictions = np.where(
        reconstruction_error > THRESHOLD,
        "Anomaly",
        "Normal"
    )

    results = data.copy()

    results["Reconstruction Error"] = reconstruction_error

    results["Prediction"] = predictions

    return results


def show_metric(label, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def get_summary(results):

    total = len(results)

    anomalies = int(
        (results["Prediction"] == "Anomaly").sum()
    )

    normal = int(
        (results["Prediction"] == "Normal").sum()
    )

    anomaly_rate = (
        anomalies / total * 100
        if total > 0 else 0
    )

    return total, normal, anomalies, anomaly_rate


def show_results_charts(results):

    counts = (
        results["Prediction"]
        .value_counts()
        .reindex(["Normal", "Anomaly"], fill_value=0)
        .reset_index()
    )

    counts.columns = ["Category", "Count"]

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Traffic Classification")

        fig = px.pie(
            counts,
            names="Category",
            values="Count",
            hole=0.55,
            color="Category",
            color_discrete_map={
                "Normal": "#22c55e",
                "Anomaly": "#ef4444"
            }
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0b1120"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        st.subheader("Reconstruction Error Distribution")

        fig = px.histogram(
            results,
            x="Reconstruction Error",
            color="Prediction",
            nbins=40,
            color_discrete_map={
                "Normal": "#22c55e",
                "Anomaly": "#ef4444"
            }
        )

        fig.add_vline(
            x=THRESHOLD,
            line_dash="dash",
            line_color="#f59e0b",
            annotation_text="Detection Threshold"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0b1120",
            xaxis_title="Reconstruction Error",
            yaxis_title="Number of Records"
        )

        st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# 8. DASHBOARD PAGE
# --------------------------------------------------

if page == "Dashboard":

    st.title("🛡️ Network Security Dashboard")

    st.write(
        "Monitor network traffic and identify unusual patterns "
        "using an Autoencoder-based anomaly detection model."
    )

    st.markdown("---")

    if st.session_state.results is None:

        st.info(
            "No detection results available yet. "
            "Go to Upload & Detection to upload your dataset."
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            show_metric("Detection Model", "Autoencoder")

        with col2:
            show_metric("Input Features", INPUT_DIM)

        with col3:
            show_metric("Threshold", f"{THRESHOLD:.4f}")

    else:

        results = st.session_state.results

        total, normal, anomalies, anomaly_rate = get_summary(results)

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            show_metric("Total Records", f"{total:,}")

        with col2:
            show_metric("Normal Records", f"{normal:,}")

        with col3:
            show_metric("Anomalies Detected", f"{anomalies:,}")

        with col4:
            show_metric("Anomaly Rate", f"{anomaly_rate:.2f}%")

        st.markdown("---")

        show_results_charts(results)

        st.markdown("---")

        st.subheader("Recent Anomaly Detections")

        anomalies_df = results[
            results["Prediction"] == "Anomaly"
        ].tail(10)

        if not anomalies_df.empty:
            st.dataframe(
                anomalies_df,
                use_container_width=True
            )
        else:
            st.success("No anomalies detected in this dataset.")


# --------------------------------------------------
# 9. UPLOAD AND DETECTION PAGE
# --------------------------------------------------

elif page == "Upload & Detection":

    st.title("📂 Upload Network Traffic Dataset")

    st.write(
        "Upload a CSV containing the same 10 PCA-transformed "
        "numeric features used to train your Autoencoder."
    )

    st.warning(
        "Important: This version accepts preprocessed 10-feature "
        "CSV files. It does not convert raw 41-feature NSL-KDD "
        "records into PCA features."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            st.success(
                f"Successfully uploaded: {uploaded_file.name}"
            )

            st.subheader("Dataset Overview")

            col1, col2, col3 = st.columns(3)

            with col1:
                show_metric("Total Rows", f"{len(df):,}")

            with col2:
                show_metric("Total Columns", len(df.columns))

            with col3:
                show_metric(
                    "Numeric Columns",
                    int(df.select_dtypes(include=np.number).shape[1])
                )

            st.markdown("---")

            st.subheader("Dataset Preview")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            numeric_columns = df.select_dtypes(
                include=np.number
            ).columns.tolist()

            st.markdown("---")

            st.subheader("Select Model Input Features")

            if len(numeric_columns) < INPUT_DIM:

                st.error(
                    f"The dataset contains only {len(numeric_columns)} "
                    f"numeric columns. The model requires {INPUT_DIM}."
                )

            else:

                if len(numeric_columns) == INPUT_DIM:

                    selected_columns = numeric_columns

                    st.success(
                        "Exactly 10 numeric columns found. "
                        "All will be used as model inputs."
                    )

                else:

                    st.info(
                        f"Found {len(numeric_columns)} numeric columns. "
                        "Select the 10 PCA features in their original training order."
                    )

                    selected_columns = st.multiselect(
                        "Select exactly 10 feature columns",
                        options=numeric_columns,
                        default=numeric_columns[:INPUT_DIM]
                    )

                if len(selected_columns) == INPUT_DIM:

                    feature_data = df[selected_columns].copy()

                    st.write("Selected features:")

                    st.code(", ".join(selected_columns))

                    st.markdown("---")

                    if st.button(
                        "🚀 Run Anomaly Detection",
                        type="primary",
                        use_container_width=True
                    ):

                        try:

                            with st.spinner(
                                "Analyzing network traffic..."
                            ):

                                results = calculate_predictions(
                                    feature_data
                                )

                            st.session_state.results = results

                            st.session_state.uploaded_filename = (
                                uploaded_file.name
                            )

                            st.success(
                                "Anomaly detection completed successfully!"
                            )

                            st.rerun()

                        except Exception as error:

                            st.error(
                                f"Detection failed: {error}"
                            )

                else:

                    st.warning(
                        f"Please select exactly {INPUT_DIM} features."
                    )

        except Exception as error:

            st.error(f"Unable to read CSV file: {error}")


# --------------------------------------------------
# 10. DETECTION RESULTS PAGE
# --------------------------------------------------

elif page == "Detection Results":

    st.title("📊 Detection Results")

    if st.session_state.results is None:

        st.info(
            "No results available. Upload a dataset and run detection first."
        )

    else:

        results = st.session_state.results

        total, normal, anomalies, anomaly_rate = get_summary(results)

        st.write(
            f"Dataset: **{st.session_state.uploaded_filename}**"
        )

        st.markdown("---")

        col1, col2, col3 = st.columns(3)

        with col1:
            show_metric("Total Records", f"{total:,}")

        with col2:
            show_metric("Normal", f"{normal:,}")

        with col3:
            show_metric("Anomalies", f"{anomalies:,}")

        st.markdown("---")

        st.subheader("Filter Detection Results")

        filter_option = st.selectbox(
            "Choose classification",
            ["All", "Normal", "Anomaly"]
        )

        search_text = st.text_input(
            "Search records"
        )

        filtered_results = results.copy()

        if filter_option != "All":

            filtered_results = filtered_results[
                filtered_results["Prediction"] == filter_option
            ]

        if search_text.strip():

            mask = filtered_results.astype(str).apply(
                lambda column: column.str.contains(
                    search_text,
                    case=False,
                    na=False
                )
            ).any(axis=1)

            filtered_results = filtered_results[mask]

        filtered_results = filtered_results.sort_values(
            "Reconstruction Error",
            ascending=False
        )

        st.write(
            f"Showing {len(filtered_results)} records"
        )

        st.dataframe(
            filtered_results,
            use_container_width=True,
            height=450
        )

        csv_data = filtered_results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Results as CSV",
            data=csv_data,
            file_name="network_anomaly_detection_results.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.markdown("---")

        st.subheader("Highest Reconstruction Errors")

        st.dataframe(
            results.nlargest(
                min(10, len(results)),
                "Reconstruction Error"
            ),
            use_container_width=True
        )


# --------------------------------------------------
# 11. ABOUT MODEL PAGE
# --------------------------------------------------

elif page == "About Model":

    st.title("🧠 About the Autoencoder")

    st.write(
        "This project uses an Autoencoder neural network "
        "to identify unusual network traffic patterns."
    )

    st.markdown("---")

    st.subheader("Model Architecture")

    architecture = pd.DataFrame({
        "Layer": [
            "Input Layer",
            "Encoder - Dense 1",
            "Encoder - Dense 2",
            "Bottleneck",
            "Decoder - Dense 1",
            "Decoder - Dense 2",
            "Output Layer"
        ],
        "Neurons": [
            10, 64, 32, 16, 32, 64, 10
        ],
        "Activation": [
            "Input",
            "ReLU",
            "ReLU",
            "ReLU",
            "ReLU",
            "ReLU",
            "Sigmoid"
        ]
    })

    st.table(architecture)

    st.markdown("---")

    st.subheader("Detection Process")

    st.markdown("""
    1. Upload preprocessed network traffic data.
    2. The Autoencoder receives 10 numerical features.
    3. The model reconstructs the input features.
    4. Reconstruction error is calculated using Mean Squared Error.
    5. The error is compared against the saved threshold.
    6. Records are classified as Normal or Anomaly.
    """)

    col1, col2 = st.columns(2)

    with col1:
        show_metric("Model Input Dimensions", INPUT_DIM)

    with col2:
        show_metric("Saved Detection Threshold", f"{THRESHOLD:.6f}")

    st.markdown("---")

    st.subheader("How Anomalies Are Identified")

    st.markdown(
        f"""
        - If reconstruction error is **less than or equal to {THRESHOLD:.6f}**:
          Normal

        - If reconstruction error is **greater than {THRESHOLD:.6f}**:
          Anomaly
        """
    )

    st.caption(
        "The model performs binary anomaly detection. "
        "It does not identify individual attack categories."
    )
