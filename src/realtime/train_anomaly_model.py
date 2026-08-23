import os
import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest


print("========================================")
print(" BITCOIN ANOMALY DETECTION MODEL")
print("========================================")


# --------------------------------------------------
# 1. Load live transaction dataset
# --------------------------------------------------

print("\nLoading live Bitcoin dataset...")

df = pd.read_csv(
    "data/live_bitcoin_transactions.csv"
)

print(
    f"Transactions loaded: {len(df)}"
)


# --------------------------------------------------
# 2. Select ML features
# --------------------------------------------------

feature_columns = [
    "size",
    "weight",
    "fee",
    "fee_rate",
    "input_count",
    "output_count",
    "total_output_satoshis",
    "btc_value"
]

X = df[feature_columns]


print("\nFeatures used by ML model:")

for feature in feature_columns:
    print("-", feature)


# --------------------------------------------------
# 3. Create Isolation Forest
# --------------------------------------------------

print("\nCreating Isolation Forest...")

model = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)


# --------------------------------------------------
# 4. Train model
# --------------------------------------------------

print("Training anomaly detection model...")

model.fit(X)

print("Training completed! ✅")


# --------------------------------------------------
# 5. Predict anomalies
# --------------------------------------------------

predictions = model.predict(X)

anomaly_scores = model.decision_function(X)


# Isolation Forest:
#  1  = normal
# -1  = anomaly

df["anomaly_prediction"] = predictions

df["anomaly_score"] = anomaly_scores


# --------------------------------------------------
# 6. Display results
# --------------------------------------------------

normal_count = (
    df["anomaly_prediction"] == 1
).sum()

anomaly_count = (
    df["anomaly_prediction"] == -1
).sum()


print("\n========================================")
print(" MODEL RESULTS")
print("========================================")

print(
    f"\nNormal transactions  : {normal_count}"
)

print(
    f"Anomalous transactions: {anomaly_count}"
)


# --------------------------------------------------
# 7. Show anomalous transactions
# --------------------------------------------------

anomalies = df[
    df["anomaly_prediction"] == -1
].copy()


print("\n========================================")
print(" DETECTED ANOMALIES")
print("========================================")


if len(anomalies) > 0:

    print(
        anomalies[
            [
                "txid",
                "btc_value",
                "fee",
                "input_count",
                "output_count",
                "anomaly_score"
            ]
        ].to_string(index=False)
    )

else:

    print("No anomalies detected.")


# --------------------------------------------------
# 8. Save model
# --------------------------------------------------

os.makedirs(
    "models",
    exist_ok=True
)

model_path = (
    "models/"
    "bitcoin_isolation_forest.pkl"
)

joblib.dump(
    model,
    model_path
)


# --------------------------------------------------
# 9. Save results
# --------------------------------------------------

os.makedirs(
    "reports",
    exist_ok=True
)

results_path = (
    "reports/"
    "live_anomaly_results.csv"
)

df.to_csv(
    results_path,
    index=False
)


print("\n========================================")
print(" MODEL SAVED")
print("========================================")

print(
    f"\nModel: {model_path}"
)

print(
    f"Results: {results_path}"
)

print("\nAnomaly detection training completed! 🚀")