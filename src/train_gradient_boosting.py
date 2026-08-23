import os
import pandas as pd
import joblib

from sklearn.ensemble import GradientBoostingClassifier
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
# 3. Merge datasets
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
# 5. Convert labels
# --------------------------------------------------

dataset["class"] = dataset["class"].map({
    "2": 0,      # Licit
    "1": 1       # Illicit
})


# --------------------------------------------------
# 6. Feature columns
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


X_train = train_data[feature_columns]
y_train = train_data["class"]

X_test = test_data[feature_columns]
y_test = test_data["class"]


print("\nTraining samples:")
print(X_train.shape)

print("\nTesting samples:")
print(X_test.shape)


# --------------------------------------------------
# 8. Create Gradient Boosting model
# --------------------------------------------------

print("\nCreating Gradient Boosting model...")

model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)


# --------------------------------------------------
# 9. Train
# --------------------------------------------------

print("Training model...")

model.fit(
    X_train,
    y_train
)

print("Training completed!")


# --------------------------------------------------
# 10. Predictions
# --------------------------------------------------

print("\nMaking predictions...")

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]


# --------------------------------------------------
# 11. Evaluation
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
print("GRADIENT BOOSTING PERFORMANCE")
print("======================================")

print(f"\nAccuracy: {accuracy:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC: {pr_auc:.4f}")


# --------------------------------------------------
# 12. Confusion Matrix
# --------------------------------------------------

print("\nConfusion Matrix:")

cm = confusion_matrix(
    y_test,
    y_pred
)

print(cm)


# --------------------------------------------------
# 13. Classification Report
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
# 14. Save model
# --------------------------------------------------

os.makedirs(
    "models",
    exist_ok=True
)

model_path = (
    "models/"
    "gradient_boosting_time_based.pkl"
)

joblib.dump(
    model,
    model_path
)

print(
    f"\nModel saved to: {model_path}"
)

print("\nGradient Boosting evaluation completed! 🚀")

