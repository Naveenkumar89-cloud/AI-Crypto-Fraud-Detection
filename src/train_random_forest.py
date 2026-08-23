import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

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
# 4. Remove unknown labels
# --------------------------------------------------

dataset = dataset[
    dataset["class"].isin(["1", "2"])
].copy()


# --------------------------------------------------
# 5. Convert labels
# --------------------------------------------------

dataset["class"] = dataset["class"].map({
    "2": 0,   # Licit
    "1": 1    # Illicit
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
# 8. Create Random Forest model
# --------------------------------------------------

print("\nCreating Random Forest model...")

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
# 10. Predict
# --------------------------------------------------

print("\nMaking predictions...")

y_pred = model.predict(X_test)


# --------------------------------------------------
# 11. Evaluate
# --------------------------------------------------

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Licit", "Illicit"]
    )
)