# NSL-KDD Network Intrusion Detection System

A machine learning-based network intrusion detection system built using the **NSL-KDD dataset**. This project compares Decision Tree and Random Forest classifiers to identify normal network traffic and classify potential cyberattacks into five categories.

The project includes data preprocessing, feature engineering, model training, evaluation, prediction, automated tests, and an interactive Streamlit dashboard.

## Project Overview

The system classifies network traffic into five categories:

- **Normal** – Legitimate network traffic.
- **DoS** – Denial of Service attacks.
- **Probe** – Network scanning and reconnaissance.
- **R2L** – Remote-to-Local attacks.
- **U2R** – User-to-Root attacks.

Two machine learning algorithms are compared:

- Decision Tree Classifier
- Random Forest Classifier

The model with the better macro F1-score is selected for the final intrusion detection pipeline.

## Dataset

This project uses the NSL-KDD dataset, an improved version of the KDD Cup 1999 dataset.

Dataset files required:

- `KDDTrain+.txt`
- `KDDTest+.txt`

Dataset dimensions:

| Dataset | Records | Features |
|---|---:|---:|
| Training | 125,973 | 43 |
| Testing | 22,544 | 43 |

Place the downloaded files inside:

```text
data/
└── raw/
    ├── KDDTrain+.txt
    └── KDDTest+.txt
```

The dataset is not included in this repository.

## Model Performance

The following results were obtained on the NSL-KDD test dataset.

### Model comparison

| Model | Accuracy | Macro F1-score |
|---|---:|---:|
| Decision Tree | 73.98% | 50.87% |
| Random Forest | 74.53% | 51.44% |

**Selected model:** Random Forest Classifier.

### Classification report

| Attack Category | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Normal | 0.65 | 0.97 | 0.78 |
| DoS | 0.96 | 0.77 | 0.85 |
| Probe | 0.84 | 0.66 | 0.74 |
| R2L | 0.88 | 0.02 | 0.03 |
| U2R | 0.54 | 0.10 | 0.17 |

The results show that the model performs better at identifying Normal and DoS traffic than rare attack categories.

In particular, R2L and U2R detection remains challenging because of class imbalance and limited examples.

These results are a baseline evaluation on NSL-KDD, not evidence of production-level detection performance.

## Project Structure

```text
nsl-kdd-intrusion-detection/
│
├── app/
│   └── dashboard.py
│
├── data/
│   └── raw/
│       ├── KDDTrain+.txt
│       └── KDDTest+.txt
│
├── models/
│   └── intrusion_detector.pkl   (generated locally)
│
├── results/
│   ├── figures/
│   │   └── confusion_matrix.png
│   │
│   └── metrics/
│       ├── classification_report.txt
│       └── model_comparison.json
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── features.py
│   ├── feature_engineering.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── train.py
│
├── tests/
│   ├── test_data_loader.py
│   ├── test_feature_engineering.py
│   ├── test_prediction.py
│   └── test_preprocessing.py
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

**Note:** Raw dataset files and generated model files are excluded from GitHub. The model is created locally by running the training script.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Himanshu-Chappala-Reddy/nsl-kdd-intrusion-detection.git
cd nsl-kdd-intrusion-detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Add the dataset

Download the NSL-KDD training and testing files and place them in `data/raw/` using the filenames specified in the Dataset section.

## Usage

Run the following commands from the project root directory.

### 1. Train the models

```bash
python -m src.train
```

This trains and compares the Decision Tree and Random Forest models.

The selected model is saved locally as:

```text
models/intrusion_detector.pkl
```

The model comparison results are saved in:

```text
results/metrics/model_comparison.json
```

### 2. Evaluate the model

```bash
python -m src.evaluation
```

This generates the classification report and confusion matrix.

### 3. Run a sample prediction

```bash
python -m src.predict
```

### 4. Launch the Streamlit dashboard

```bash
streamlit run app/dashboard.py
```

The dashboard provides:

- Dataset overview
- Attack category distribution
- Model performance metrics
- Confusion matrix visualization
- Attack analysis
- Interactive traffic prediction

## Testing

Run the automated tests using:

```bash
python -m pytest tests/ -v
```

The test suite covers:

- Dataset loading
- Data preprocessing
- Feature engineering
- Prediction functionality

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- Pytest
- Joblib

## Limitations and Future Improvements

Current limitations:

- Class imbalance affects the detection of rare attacks.
- R2L and U2R recall scores are low.
- The system has been evaluated on NSL-KDD rather than live network traffic.
- Dashboard predictions are demonstrations and are not connected to a production network monitoring system.

Potential improvements:

- Apply advanced techniques for imbalanced datasets.
- Explore XGBoost and other ensemble models.
- Improve detection of rare attack categories.
- Evaluate using additional network traffic datasets.
- Integrate real-time network traffic monitoring.
- Add explainable AI techniques for model predictions.

## Disclaimer

This project is developed for educational and research purposes. It is a machine learning prototype and should not be considered a production-ready network intrusion prevention or detection system.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Dashboard Preview

![NSL-KDD Intrusion Detection Dashboard](screenshots/nsl-kdd-dashboard.png)