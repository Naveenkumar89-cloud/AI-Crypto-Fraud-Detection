# AI-Based Crypto Fraud Detection System

## 📌 Project Overview

The AI-Based Crypto Fraud Detection System is a Machine Learning project designed to identify potentially illicit cryptocurrency transactions.

The project uses the Elliptic Bitcoin Transaction Dataset, which contains transaction IDs, time steps, transaction features, and class labels.

Machine Learning models are trained using transaction-level features to classify transactions as:

- **Licit** – legitimate transaction
- **Illicit** – potentially fraudulent or illegal transaction

The system also provides fraud probability, risk level, and final transaction classification for an individual transaction.

---

## 🎯 Objectives

The main objectives of this project are:

1. To analyze cryptocurrency transaction data.
2. To preprocess and prepare transaction data for Machine Learning.
3. To identify illicit cryptocurrency transactions.
4. To train Machine Learning classification models.
5. To evaluate model performance using multiple metrics.
6. To perform time-based evaluation using future transactions.
7. To identify the most important transaction features.
8. To optimize the classification threshold.
9. To predict the fraud probability of an individual transaction.

---

## 📊 Dataset

This project uses the **Elliptic Bitcoin Transaction Dataset**.

The dataset contains:

- Transaction ID (`txId`)
- Time step (`time_step`)
- 165 transaction features
- Transaction class

The original class labels are:

| Original Class | Meaning |
|---|---|
| 1 | Illicit |
| 2 | Licit |
| unknown | Unlabeled |

For Machine Learning:

| Converted Label | Meaning |
|---|---|
| 0 | Licit |
| 1 | Illicit |

Unknown transactions are removed before model training.

---

## 🧠 Machine Learning Approach

The project follows this pipeline:

```text
Raw Elliptic Dataset
        ↓
Dataset Inspection
        ↓
Feature and Class Loading
        ↓
Merge Transaction Features + Classes
        ↓
Remove Unknown Transactions
        ↓
Convert Class Labels
        ↓
Feature Selection
        ↓
Train/Test Split
        ↓
Machine Learning Model
        ↓
Prediction
        ↓
Model Evaluation
        ↓
Threshold Optimization
        ↓
Transaction-Level Prediction        ↓
        ↓
Final Risk Decision
---

---

## 📈 Model Performance

### Random Forest – Random Split

The baseline Random Forest achieved the following results:

| Metric | Score |
|---|---:|
| Accuracy | 98.95% |
| ROC-AUC | 99.72% |
| PR-AUC | 98.50% |

### Random Forest – Time-Based Evaluation

The time-based Random Forest achieved:

| Metric | Score |
|---|---:|
| Accuracy | 97.70% |
| ROC-AUC | 93.96% |
| PR-AUC | 79.79% |

For the time-based test:

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Licit | 0.98 | 0.99 | 0.99 |
| Illicit | 0.90 | 0.72 | 0.80 |

The time-based evaluation is important because the model is trained on earlier transactions and tested on later transactions.

---

## 🤖 Machine Learning Models

### 1. Random Forest

Random Forest is the primary Machine Learning model used in this project.

Configuration:

- Number of estimators: 200
- Class weight: Balanced
- Random state: 42
- Number of CPU jobs: -1

The Random Forest model was evaluated using both random train/test splitting and time-based evaluation.

The time-based Random Forest was selected as the main model for transaction-level prediction.

### 2. Gradient Boosting

Gradient Boosting was used as a comparison model.

Configuration:

- Number of estimators: 200
- Learning rate: 0.05
- Maximum depth: 3
- Random state: 42

The Gradient Boosting model was evaluated using the same time-based approach as the Random Forest.

### Model Comparison

| Model | Accuracy | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| Random Forest | 97.70% | 93.96% | 79.79% |
| Gradient Boosting | 97.16% | 90.77% | 78.24% |

Based on the time-based evaluation, Random Forest performed better than Gradient Boosting and was selected as the primary model for transaction prediction.

---

## 🔍 Feature Importance

Feature importance analysis was performed using the trained time-based Random Forest model.

The analysis identifies which transaction features contributed most to the model's classification decisions.

The top important features include:

- `feature_47`
- `feature_55`
- `feature_53`
- `feature_43`
- `feature_49`
- `feature_41`
- `feature_18`
- `feature_2`
- `feature_90`
- `feature_5`

The complete feature importance values are stored in:

```text
reports/feature_importance.csv

---

## ⚙️ Threshold Optimization

The Random Forest model generates a probability indicating how likely a transaction is to belong to the illicit class.

Instead of using only the default threshold of 0.50, multiple thresholds were evaluated to find a better balance between precision and recall.

The tested thresholds ranged from:

```text
0.20 to 0.70

---

## 🔎 Transaction Prediction

The project includes an individual transaction prediction system.

The user provides a transaction ID, and the system:

1. Finds the transaction in the dataset.
2. Extracts its 165 transaction features.
3. Loads the trained time-based Random Forest model.
4. Calculates the probability of the transaction being illicit.
5. Applies the optimized threshold of 0.55.
6. Displays the fraud probability, risk level, and final decision.

### Example Prediction

```text
Transaction ID     : 232629023
Time Step          : 1
Fraud Probability  : 99.00%
Risk Level         : HIGH
Decision            : ILLICIT
Threshold          : 0.55

---

## 📁 Project Structure

```text
AI-Crypto-Fraud-Detection/
│
├── data/
│   ├── elliptic_txs_classes.csv
│   ├── elliptic_txs_edgelist.csv
│   └── elliptic_txs_features.csv
│
├── models/
│   ├── random_forest_baseline.pkl
│   ├── random_forest_time_based.pkl
│   └── gradient_boosting_time_based.pkl
│
├── reports/
│   ├── confusion_matrix.png
│   ├── feature_importance.csv
│   ├── feature_importance.png
│   ├── precision_recall_curve.png
│   └── roc_curve.png
│
├── src/
│   ├── check_dataset.py
│   ├── check_features.py
│   ├── check_time_steps.py
│   ├── download_classes.py
│   ├── download_remaining_data.py
│   ├── evaluate_random_forest.py
│   ├── feature_importance.py
│   ├── find_illicit.py
│   ├── merge_dataset.py
│   ├── predict_transaction.py
│   ├── prepare_dataset.py
│   ├── split_dataset.py
│   ├── threshold_optimization.py
│   ├── time_based_evaluation.py
│   ├── train_gradient_boosting.py
│   └── train_random_forest.py
│
├── dashboard/
├── venv/
└── README.md

---

## 🛠️ Technologies Used

### Programming Language
- Python

### Libraries and Frameworks
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Requests

### Development Tools
- Visual Studio Code
- PowerShell
- Python Virtual Environment (`venv`)

---

## ⚙️ Installation

### 1. Clone or download the project

Open the project folder in Visual Studio Code.

### 2. Create a virtual environment

```bash
python -m venv venv

---

## ▶️ How to Run the Project

Make sure you are inside the project directory:

```powershell
cd "C:\Users\Naveen\OneDrive\Desktop\AI-Crypto-Fraud-Detection"

---

## 📦 Generated Files

The project generates trained Machine Learning models and evaluation reports.

### Trained Models

The trained models are stored in the `models/` directory.

| File | Description |
|---|---|
| `random_forest_baseline.pkl` | Random Forest model trained using a random train/test split |
| `random_forest_time_based.pkl` | Random Forest model trained using time-based evaluation |
| `gradient_boosting_time_based.pkl` | Gradient Boosting model trained using time-based evaluation |

### Evaluation Reports

The evaluation results are stored in the `reports/` directory.

| File | Description |
|---|---|
| `confusion_matrix.png` | Confusion matrix visualization |
| `roc_curve.png` | ROC curve visualization |
| `precision_recall_curve.png` | Precision-Recall curve visualization |
| `feature_importance.csv` | Feature importance values |
| `feature_importance.png` | Top 20 important features visualization |

These files help analyze the performance and behavior of the trained Machine Learning models.

---

## 📊 Results and Conclusion

The project successfully demonstrates the use of Machine Learning for detecting potentially illicit cryptocurrency transactions.

The Random Forest model performed better than the Gradient Boosting model in the time-based evaluation.

### Final Time-Based Results

| Model | Accuracy | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| Random Forest | 97.70% | 93.96% | 79.79% |
| Gradient Boosting | 97.16% | 90.77% | 78.24% |

Based on these results, the **Random Forest model** was selected as the primary model for transaction-level prediction.

The system can calculate an illicit transaction probability and classify a transaction as **Licit** or **Illicit** using the optimized threshold of **0.55**.

### Example Test

A known illicit transaction was tested:

```text
Transaction ID     : 232629023
Actual Class       : Illicit
Fraud Probability  : 99.00%
AI Decision        : ILLICIT
Risk Level         : HIGH