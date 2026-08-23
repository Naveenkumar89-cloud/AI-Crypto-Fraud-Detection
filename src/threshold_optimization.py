import pandas as pd
import joblib

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

print("Loading model...")

# --------------------------------------------------
# 1. Load trained Random Forest
# --------------------------------------------------

model = joblib.load(
    "models/random_forest_time_based.pkl"
)

print("Model loaded successfully!")


# --------------------------------------------------
# 2. Load features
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
# 3. Load classes
# --------------------------------------------------

classes = pd.read_csv(
    "data/elliptic_txs_classes.csv"
)


# --------------------------------------------------
# 4. Merge
# --------------------------------------------------

dataset = features.merge(
    classes,
    on="txId",
    how="inner"
)


# --------------------------------------------------
# 5. Remove unknown transactions
# --------------------------------------------------

dataset = dataset[
    dataset["class"].isin(["1", "2"])
].copy()


# --------------------------------------------------
# 6. Convert labels
# --------------------------------------------------

dataset["class"] = dataset["class"].map({
    "2": 0,
    "1": 1
})


# --------------------------------------------------
# 7. Time-based test data
# --------------------------------------------------

test_data = dataset[
    dataset["time_step"] >= 35
].copy()


# --------------------------------------------------
# 8. Features and target
# --------------------------------------------------

feature_columns = [
    f"feature_{i}"
    for i in range(1, 166)
]

X_test = test_data[feature_columns]
y_test = test_data["class"]


# --------------------------------------------------
# 9. Get fraud probabilities
# --------------------------------------------------

print("Calculating fraud probabilities...")

y_prob = model.predict_proba(
    X_test
)[:, 1]


# --------------------------------------------------
# 10. Test different thresholds
# --------------------------------------------------

thresholds = [
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70
]


print("\n==============================================")
print("THRESHOLD OPTIMIZATION")
print("==============================================")

print(
    "\nThreshold | Precision | Recall | F1"
)

print("----------------------------------------------")


best_threshold = 0
best_f1 = 0


for threshold in thresholds:

    y_pred = (
        y_prob >= threshold
    ).astype(int)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    print(
        f"{threshold:9.2f} | "
        f"{precision:9.3f} | "
        f"{recall:6.3f} | "
        f"{f1:5.3f}"
    )

    if f1 > best_f1:

        best_f1 = f1
        best_threshold = threshold


# --------------------------------------------------
# 11. Best threshold
# --------------------------------------------------

print("\n==============================================")

print(
    f"Best Threshold: {best_threshold:.2f}"
)

print(
    f"Best F1 Score: {best_f1:.3f}"
)


# --------------------------------------------------
# 12. Confusion matrix for best threshold
# --------------------------------------------------

best_predictions = (
    y_prob >= best_threshold
).astype(int)


cm = confusion_matrix(
    y_test,
    best_predictions
)


print("\nConfusion Matrix at Best Threshold:")

print(cm)


print("\nDone! 🚀")