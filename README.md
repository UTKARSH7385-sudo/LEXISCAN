<div align="center">

# ⚖️ LEXISCAN

### AI-Powered Legal Notice Analysis

A complete machine learning pipeline that classifies, scores, and analyzes legal notices — covering category, risk, urgency, anomaly detection, and clustering.

<!-- 🖼️ SCREENSHOT — drop a capture of your running app at docs/screenshot.png and this will render automatically -->
<p align="center">
  <img src="docs/screenshot.png" alt="LEXISCAN Screenshot" width="90%">
</p>

<!-- BADGES -->
<p align="center">
  <img src="https://img.shields.io/badge/python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/framework-streamlit-FF4B4B.svg" alt="Streamlit">
  <img src="https://img.shields.io/badge/ML-scikit--learn-F89939.svg" alt="scikit-learn">
  <img src="https://img.shields.io/badge/status-active-success.svg" alt="Status">
</p>

[Features](#-features) •
[Quick Start](#-quick-start) •
[Project Structure](#-project-structure) •
[Models](#-models) •
[Results](#-results)

</div>

---

## ✨ Features

| Feature | Description |
|---|---|
| 📑 **Multi-class Classification** | Categorizes legal notices into distinct types (Tax, SEBI, RBI, ED, Civil, Labour, GST, etc.) |
| ⚠️ **Risk Scoring** | Regression model predicts risk level for each notice |
| 🕐 **Urgency Detection** | Classifies how time-sensitive a notice is |
| 🚨 **Anomaly Detection** | `IsolationForest` flags unusual notices that don't fit learned patterns |
| 🎯 **Clustering** | `KMeans` groups similar notices for thematic exploration |
| 📊 **Interactive Dashboard** | Streamlit app with plots, batch predictions, and PDF parsing |
| 📄 **PDF Ingestion** | Extracts text from sample legal notice PDFs via `pdfplumber` & `PyPDF2` |
| 🧪 **Rich EDA** | Word frequencies, per-category distributions, feature overviews |

---

## 🚀 Quick Start

### 1. Clone
```bash
git clone https://github.com/UTKARSH7385-sudo/LEXISCAN.git
cd LEXISCAN
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate models (skip if `models/` is already populated)
Open and run all cells in `lexiscan.ipynb`. This trains and saves all `.pkl` files.

### 4. Launch the app
```bash
python -m streamlit run app.py
```
> Note: on Windows, if `streamlit` isn't on PATH, use `python -m streamlit run app.py` instead.

The app opens at **http://localhost:8501**.

---

## 📁 Project Structure

```
LEXISCAN/
├── app.py                       # Streamlit application
├── lexiscan.ipynb               # EDA + training notebook
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── sample_notices.csv       # Training dataset
│   ├── batch_predictions.csv    # Sample output
│   ├── sample_pdfs/             # PDF notices for testing
│   └── *.png                    # EDA visualizations
├── models/                      # Trained artifacts (gitignored)
│   ├── classifier.pkl
│   ├── risk_model.pkl
│   ├── urgency_model.pkl
│   ├── anomaly_model.pkl
│   ├── cluster_model.pkl
│   ├── svd_reducer.pkl
│   ├── tfidf_vectorizer.pkl
│   └── *_encoder.pkl
└── docs/                        # README assets (screenshots)
```

---

## 🧠 Models

| Model | Purpose | Algorithm |
|---|---|---|
| `classifier` | Notice type | `RandomForestClassifier` / `GradientBoostingClassifier` |
| `risk_model` | Risk score | `RandomForestRegressor` |
| `urgency_model` | Urgency level | `GradientBoostingClassifier` |
| `anomaly_model` | Outlier detection | `IsolationForest` |
| `cluster_model` | Topic grouping | `KMeans` |
| `svd_reducer` | Dim. reduction | `TruncatedSVD` |
| `tfidf_vectorizer` | Text features | `TfidfVectorizer` |
| `*_encoder` | Label encoding | `LabelEncoder` |

All models are persisted via `joblib` and loaded by `app.py` at runtime.

---

## 📈 Results

The `data/` folder contains visualizations generated from the training notebook:

- **`dataset_overview.png`** — distribution of notice categories
- **`word_frequency.png`** — most common terms across notices
- **`per_category_words.png`** — vocabulary broken down by category
- **`feature_overview.png`** — TF-IDF feature distributions
- **`model_evaluation.png`** — classification metrics & confusion matrix
- **`prediction_results.png`** — sample predictions on the test set

---

## 🛠️ Requirements

- Python **3.8+**
- See [`requirements.txt`](./requirements.txt) for the full list:
  - `numpy`, `pandas`, `scipy`
  - `scikit-learn`, `nltk`
  - `matplotlib`, `seaborn`, `plotly`
  - `streamlit`
  - `pdfplumber`, `PyPDF2`, `reportlab`

---

## 📜 License

This project is released for educational purposes. Add a `LICENSE` file (MIT recommended) if you plan to make it open-source.

---

## 🙌 Acknowledgements

Built as a portfolio project demonstrating end-to-end NLP + ML on a domain-specific (legal) text dataset.

<div align="center">
  ⭐ If you find this useful, consider starring the repo!
</div>
