# 🛡️ Network Traffic Anomaly Detection Using Machine Learning

## 📌 Project Overview

Network security is an important aspect of modern communication systems. With the increasing number of cyberattacks, identifying unusual network activities has become essential for protecting computer networks.

This project focuses on detecting anomalous network traffic using Machine Learning and Deep Learning techniques.

The project explores four algorithms and uses an **Autoencoder Neural Network** as the final anomaly detection model.

A Streamlit-based web application provides an interactive interface where users can upload network traffic data, perform anomaly detection, visualize results, and download prediction reports.

The system classifies network traffic into two categories:

- **Normal:** Network traffic that exhibits normal patterns.
- **Anomaly:** Network traffic that exhibits unusual patterns.

---

## 🎯 Project Objectives

- Analyze network traffic data to identify unusual patterns.
- Perform data preprocessing and feature engineering.
- Apply feature selection and dimensionality reduction.
- Experiment with multiple machine learning algorithms.
- Develop an Autoencoder-based anomaly detection model.
- Calculate reconstruction errors to identify anomalous records.
- Build an interactive Streamlit dashboard.
- Generate downloadable prediction results.

---

## 📊 Dataset Description

### NSL-KDD Dataset

This project uses the **NSL-KDD dataset**, a widely used benchmark dataset for network intrusion detection research.

NSL-KDD is derived from the KDD Cup 1999 dataset and addresses some of its limitations, including redundant records.

It contains network connection records with information about traffic characteristics, connection behavior, and network activities.

### Dataset Source

**Primary dataset used in this project:**

[NSL-KDD Dataset – Hugging Face (Mireu-Lab)](https://huggingface.co/datasets/Mireu-Lab/NSL-KDD)

**Dataset files:**
- [Training Dataset – train.csv](https://huggingface.co/datasets/Mireu-Lab/NSL-KDD/resolve/main/train.csv)
- [Dataset Repository and Test Split](https://huggingface.co/datasets/Mireu-Lab/NSL-KDD/tree/main)

**Original NSL-KDD dataset information:**

https://www.unb.ca/cic/datasets/nsl.html

### Dataset Structure

The dataset contains **42 columns**:

- 41 input features.
- 1 class label.

The features include numerical and categorical attributes describing network connections.

### Dataset Features

| Feature Category | Description | Examples |
|---|---|---|
| Basic connection features | Information about network connections | duration, protocol_type, service, flag |
| Traffic volume features | Amount of data transferred | src_bytes, dst_bytes |
| Content-related features | Login and access-related activities | hot, num_failed_logins, root_shell |
| Time-based traffic features | Connection counts and error rates | count, srv_count, serror_rate |
| Host-based traffic features | Destination host connection statistics | dst_host_count, dst_host_srv_count |
| Class label | Network traffic classification | normal, anomaly |

### Important Features

Some of the important dataset columns are:

- `duration`
- `protocol_type`
- `service`
- `flag`
- `src_bytes`
- `dst_bytes`
- `land`
- `wrong_fragment`
- `urgent`
- `hot`
- `num_failed_logins`
- `logged_in`
- `num_compromised`
- `root_shell`
- `su_attempted`
- `num_root`
- `num_file_creations`
- `num_shells`
- `num_access_files`
- `num_outbound_cmds`
- `is_host_login`
- `is_guest_login`
- `count`
- `srv_count`
- `serror_rate`
- `srv_serror_rate`
- `rerror_rate`
- `srv_rerror_rate`
- `same_srv_rate`
- `diff_srv_rate`
- `srv_diff_host_rate`
- `dst_host_count`
- `dst_host_srv_count`
- `dst_host_same_srv_rate`
- `dst_host_diff_srv_rate`
- `dst_host_same_src_port_rate`
- `dst_host_srv_diff_host_rate`
- `dst_host_serror_rate`
- `dst_host_srv_serror_rate`
- `dst_host_rerror_rate`
- `dst_host_srv_rerror_rate`

The final column, `class`, represents the traffic label.

**Note:** The dataset also contains categorical features such as `protocol_type`, `service`, and `flag`, which require encoding before being used by machine learning models.

---

## ⚙️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and preprocessing |
| TensorFlow / Keras | Autoencoder implementation |
| Matplotlib / Seaborn | Data analysis and visualization |
| Plotly | Interactive dashboard charts |
| Streamlit | Web application development |
| Jupyter Notebook | Model development and experimentation |

---

## 🧠 Machine Learning Algorithms

Four algorithms were explored in this project.

### 1. One-Class SVM

One-Class Support Vector Machine is an unsupervised anomaly detection algorithm that learns the boundary of normal data and identifies observations that fall outside that boundary.

### 2. Autoencoder

An Autoencoder is a neural network that learns to reconstruct its input data.

It consists of:

- **Encoder:** Compresses input features into a lower-dimensional representation.
- **Bottleneck:** Learns a compact representation of the input.
- **Decoder:** Reconstructs the input from the compressed representation.

The model identifies anomalies through reconstruction error.

### 3. DBSCAN

DBSCAN (Density-Based Spatial Clustering of Applications with Noise) is a clustering algorithm that groups closely located data points and identifies points that do not belong to dense clusters.

These isolated points can be treated as potential anomalies.

### 4. Isolation Forest

Isolation Forest is an ensemble-based anomaly detection algorithm that identifies unusual observations by isolating them through random partitioning.

**Implementation note:** The notebook's experiment labelled Random Cut Forest (RCF) uses Isolation Forest. Therefore, it is described here according to its actual implementation.

---

## 🏗️ Autoencoder Architecture

The Autoencoder is used as the final detection model in the application.

### Model Architecture

| Layer | Neurons | Activation |
|---|---:|---|
| Input Layer | 10 | Input |
| Encoder Layer 1 | 64 | ReLU |
| Encoder Layer 2 | 32 | ReLU |
| Bottleneck Layer | 16 | ReLU |
| Decoder Layer 1 | 32 | ReLU |
| Decoder Layer 2 | 64 | ReLU |
| Output Layer | 10 | Sigmoid |

### Model Configuration

- Optimizer: Adam
- Learning Rate: 0.001
- Loss Function: Mean Squared Error (MSE)
- Epochs: 50
- Batch Size: 32

### Anomaly Detection Using Reconstruction Error

The Autoencoder attempts to reconstruct the input features.

The reconstruction error is calculated using Mean Squared Error:

MSE = (1/n) × Σ(xᵢ - x̂ᵢ)²

Where:

- xᵢ represents the original input value.
- x̂ᵢ represents the reconstructed value.
- n represents the number of input features.

The reconstruction error is compared with a predefined threshold:

- If reconstruction error is less than or equal to the threshold → **Normal**.
- If reconstruction error is greater than the threshold → **Anomaly**.

The existing saved threshold is **3.900669**.

---

## 🔄 Project Workflow

1. Load the NSL-KDD network traffic dataset.
2. Perform data preprocessing.
3. Convert categorical features into numerical representations using one-hot encoding.
4. Separate input features and target labels.
5. Split the dataset into training and testing sets.
6. Apply feature scaling.
7. Perform correlation-based feature reduction.
8. Apply Recursive Feature Elimination (RFE) for feature selection.
9. Apply Principal Component Analysis (PCA) to reduce the selected features to 10 components.
10. Train and experiment with multiple machine learning algorithms.
11. Use the Autoencoder to reconstruct input features.
12. Calculate reconstruction errors.
13. Compare reconstruction errors with the saved threshold.
14. Classify records as Normal or Anomaly.
15. Display results through the Streamlit application.

---

## 🖥️ Streamlit Application

The project includes an interactive web application developed using Streamlit.

### Application Features

**1. Dashboard**
- Total number of analyzed records.
- Number of normal records.
- Number of detected anomalies.
- Anomaly percentage.
- Traffic classification chart.
- Reconstruction error distribution.

**2. Upload & Detection**
- Upload a CSV file.
- Preview uploaded data.
- Check the number of records and features.
- Select the required numerical input features.
- Run Autoencoder-based anomaly detection.

**3. Detection Results**
- View normal and anomalous records.
- Filter results by classification.
- Search through records.
- Sort records by reconstruction error.
- Download prediction results as CSV.

**4. About Model**
- View Autoencoder architecture.
- Understand the detection workflow.
- View the reconstruction error threshold.
- Understand how anomalies are identified.

---

## 📁 Project Structure

```text
Network-Traffic-Anomaly-Detection/
│
├── Anomaly.ipynb
│
├── autoencoder_model.h5
│
├── anomaly_data.pkl
│
├── streamlit_app.py
│
└── README.md
```

### File Description

| File | Description |
|---|---|
| Anomaly.ipynb | Jupyter Notebook containing data preprocessing, model experimentation, and Autoencoder development. |
| autoencoder_model.h5 | Saved trained Autoencoder model. |
| anomaly_data.pkl | Stores the detection threshold and model metadata. |
| streamlit_app.py | Streamlit application for uploading data and performing anomaly detection. |
| README.md | Project documentation. |

---

### Prerequisites

- Python 3.10
- pip
- Jupyter Notebook (for notebook execution)
- Required Python libraries

## 📥 Input Data Requirements

The current Streamlit application expects a CSV file containing:

- Exactly 10 numerical input features.
- PCA-transformed values.
- The same feature order and PCA coordinate system used during Autoencoder training.

**Important:** The current application does not automatically convert the original 41-feature NSL-KDD dataset into the 10 PCA components.

The saved pickle file contains the detection threshold and model metadata, but does not contain the complete preprocessing transformers.

Therefore, a raw 42-column NSL-KDD CSV cannot be directly uploaded for prediction using the current application.

---

## 📈 Expected Output

After uploading a compatible CSV file, the application generates:

- Normal and anomaly classifications.
- Reconstruction error for each record.
- Total records analyzed.
- Number of normal records.
- Number of anomalous records.
- Anomaly detection percentage.
- Interactive visualizations.
- Downloadable CSV prediction reports.

The model performs binary anomaly detection. It does not currently identify specific attack categories such as DoS, Probe, R2L, or U2R.

---

## ⚠️ Limitations

- The current application supports preprocessed 10-feature PCA input rather than raw network traffic data.
- The original preprocessing transformers are not included in the saved model artifacts.
- The application performs CSV-based detection, not real-time packet monitoring.
- The Autoencoder provides binary Normal/Anomaly predictions rather than individual attack-type classifications.
- Model performance metrics must be validated using correctly aligned ground-truth labels before reporting them as final results.

---

## 🔮 Future Enhancements

- Integrate the complete preprocessing pipeline into the application.
- Support direct uploads of raw NSL-KDD datasets.
- Add real-time network traffic monitoring.
- Identify and classify different network attack categories.
- Improve model evaluation using precision, recall, F1-score, and confusion matrices.
- Add historical detection reports and analytics.
- Develop an alert mechanism for suspicious network activities.

---

## 👨‍💻 Conclusion

This project demonstrates the application of Machine Learning and Deep Learning techniques for network traffic anomaly detection.

By experimenting with multiple algorithms and using an Autoencoder as the final detection model, the system identifies unusual traffic patterns through reconstruction error analysis.

The Streamlit application provides an interactive platform for uploading compatible network traffic data, detecting anomalies, visualizing results, and downloading reports.

The project provides a foundation for further development of intelligent network intrusion detection systems.

---

**Project:** Network Traffic Anomaly Detection Using Machine Learning  
**Dataset:** NSL-KDD – Mireu-Lab  
**Primary Model:** Autoencoder Neural Network  
**Interface:** Streamlit
