import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

# Create folders if they don't exist
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

print("Loading dataset...")

# --------------------------------------------------
# 1. Load features
# --------------------------------------------------

features = pd.read_csv(
    "data/elliptic_txs_features.csv",
    header=None
)

columns = ["txId", "time_step"]

columns += [
    f"feature_{i}"
    for i in range(1, 166)
]

features.columns = columns


# --------------------------------------------------
# 2. Load classes
# --------------------------------------------------

classes = pd.read_csv(
    "data/elliptic_txs_classes.csv"
)


# --------------------------------------------------
# 3. Merge
# --------------------------------------------------

dataset = features.merge(
    classes,
    on="txId",
    how="left"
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
    "2": 0,       # Licit
    "1": 1        # Illicit
})


# --------------------------------------------------
# 6. Create X and y
# --------------------------------------------------

feature_columns = [
    f"feature_{i}"
    for i in range(1, 166)
]

X = dataset[feature_columns]
y = dataset["class"]


# --------------------------------------------------
# 7. Train/Test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# --------------------------------------------------
# 8. Create model
# --------------------------------------------------

print("\nCreating Random Forest...")

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)


# --------------------------------------------------
# 9. Train
# --------------------------------------------------

print("Training model...")

model.fit(X_train, y_train)

print("Training completed!")


# --------------------------------------------------
# 10. Predictions
# --------------------------------------------------

y_pred = model.predict(X_test)

# Probability of class 1 = Illicit
y_prob = model.predict_proba(X_test)[:, 1]


# --------------------------------------------------
# 11. Evaluation
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)
average_precision = average_precision_score(y_test, y_prob)

print("\n===================================")
print("MODEL PERFORMANCE")
print("===================================")

print(f"\nAccuracy: {accuracy:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC: {average_precision:.4f}")

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Licit", "Illicit"]
    )
)


# --------------------------------------------------
# 12. Save model
# --------------------------------------------------

model_path = "models/random_forest_baseline.pkl"

joblib.dump(model, model_path)

print(f"\nModel saved to: {model_path}")


# --------------------------------------------------
# 13. Confusion Matrix
# --------------------------------------------------

plt.figure(figsize=(6, 5))

plt.imshow(cm)

plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks(
    [0, 1],
    ["Licit", "Illicit"]
)

plt.yticks(
    [0, 1],
    ["Licit", "Illicit"]
)

for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    "reports/confusion_matrix.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 14. ROC Curve
# --------------------------------------------------

fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC = {roc_auc:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Guess"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.tight_layout()

plt.savefig(
    "reports/roc_curve.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 15. Precision-Recall Curve
# --------------------------------------------------

precision, recall, _ = precision_recall_curve(
    y_test,
    y_prob
)

plt.figure(figsize=(7, 5))

plt.plot(
    recall,
    precision,
    label=f"Random Forest (AP = {average_precision:.3f})"
)

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.title("Precision-Recall Curve")

plt.legend()

plt.tight_layout()

plt.savefig(
    "reports/precision_recall_curve.png",
    dpi=300
)

plt.close()


print("\nEvaluation graphs saved successfully!")

print("\nDone! 🚀")