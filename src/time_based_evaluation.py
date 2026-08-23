import os
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)

print("Loading dataset...")

# --------------------------------------------------
# 1. Load features
# --------------------------------------------------

features = pd.read_csv(
    "data/elliptic_txs_features.csv",
    header=None
)

features.columns = (
    ["txId", "time_step"]
    + [f"feature_{i}" for i in range(1, 166)]
)


# --------------------------------------------------
# 2. Load classes
# --------------------------------------------------

classes = pd.read_csv(
    "data/elliptic_txs_classes.csv"
)


# --------------------------------------------------
# 3. Merge features + classes
# --------------------------------------------------

dataset = features.merge(
    classes,
    on="txId",
    how="inner"
)


# --------------------------------------------------
# 4. Remove unknown transactions
# --------------------------------------------------

dataset = dataset[
    dataset["class"].isin(["1", "2"])
].copy()


# --------------------------------------------------
# 5. Convert class labels
# --------------------------------------------------

dataset["class"] = dataset["class"].map({
    "2": 0,       # Licit
    "1": 1        # Illicit
})


# --------------------------------------------------
# 6. Define feature columns
# --------------------------------------------------

feature_columns = [
    f"feature_{i}"
    for i in range(1, 166)
]


# --------------------------------------------------
# 7. Time-based split
# --------------------------------------------------

train_data = dataset[
    dataset["time_step"] <= 34
].copy()

test_data = dataset[
    dataset["time_step"] >= 35
].copy()


print("\nTime-Based Split")
print("----------------")

print("Training time steps: 1 - 34")
print("Testing time steps: 35 - 49")

print("\nTraining samples:")
print(train_data.shape)

print("\nTesting samples:")
print(test_data.shape)


# --------------------------------------------------
# 8. Create X and y
# --------------------------------------------------

X_train = train_data[feature_columns]
y_train = train_data["class"]

X_test = test_data[feature_columns]
y_test = test_data["class"]


# --------------------------------------------------
# 9. Show class distribution
# --------------------------------------------------

print("\nTraining Class Distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting Class Distribution:")
print(y_test.value_counts().sort_index())


# --------------------------------------------------
# 10. Create Random Forest
# --------------------------------------------------

print("\nCreating Random Forest...")

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)


# --------------------------------------------------
# 11. Train
# --------------------------------------------------

print("Training model...")

model.fit(X_train, y_train)

print("Training completed!")


# --------------------------------------------------
# 12. Predictions
# --------------------------------------------------

print("\nMaking predictions...")

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]


# --------------------------------------------------
# 13. Evaluation
# --------------------------------------------------

accuracy = accuracy_score(
    y_test,
    y_pred
)

roc_auc = roc_auc_score(
    y_test,
    y_prob
)

pr_auc = average_precision_score(
    y_test,
    y_prob
)


print("\n======================================")
print("TIME-BASED MODEL PERFORMANCE")
print("======================================")

print(f"\nAccuracy: {accuracy:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC: {pr_auc:.4f}")


# --------------------------------------------------
# 14. Confusion Matrix
# --------------------------------------------------

print("\nConfusion Matrix:")

cm = confusion_matrix(
    y_test,
    y_pred
)

print(cm)


# --------------------------------------------------
# 15. Classification Report
# --------------------------------------------------

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Licit",
            "Illicit"
        ]
    )
)


# --------------------------------------------------
# 16. Save time-based model
# --------------------------------------------------

os.makedirs(
    "models",
    exist_ok=True
)

model_path = (
    "models/"
    "random_forest_time_based.pkl"
)

joblib.dump(
    model,
    model_path
)

print(
    f"\nModel saved to: {model_path}"
)

print("\nTime-based evaluation completed! 🚀")