import pandas as pd
import joblib


print("========================================")
print(" AI CRYPTO FRAUD DETECTION SYSTEM")
print("========================================")


# --------------------------------------------------
# 1. Load trained model
# --------------------------------------------------

print("\nLoading AI model...")

model = joblib.load(
    "models/random_forest_time_based.pkl"
)

print("Model loaded successfully!")


# --------------------------------------------------
# 2. Load transaction features
# --------------------------------------------------

print("\nLoading transaction data...")

features = pd.read_csv(
    "data/elliptic_txs_features.csv",
    header=None
)

features.columns = (
    ["txId", "time_step"]
    + [f"feature_{i}" for i in range(1, 166)]
)

print(
    f"Transactions loaded: {len(features)}"
)


# --------------------------------------------------
# 3. Ask user for transaction ID
# --------------------------------------------------

print("\nExample Transaction IDs:")
print(features["txId"].head(10).tolist())

tx_id = int(
    input("\nEnter Transaction ID: ")
)


# --------------------------------------------------
# 4. Find transaction
# --------------------------------------------------

transaction = features[
    features["txId"] == tx_id
]


if transaction.empty:

    print("\n❌ Transaction not found.")

    exit()


# --------------------------------------------------
# 5. Extract features
# --------------------------------------------------

feature_columns = [
    f"feature_{i}"
    for i in range(1, 166)
]

X = transaction[feature_columns]


# --------------------------------------------------
# 6. Predict fraud probability
# --------------------------------------------------

probability = model.predict_proba(
    X
)[0][1]


probability_percent = probability * 100


# --------------------------------------------------
# 7. Apply threshold
# --------------------------------------------------

threshold = 0.55


if probability >= threshold:

    decision = "ILLICIT"
    risk = "HIGH 🚨"

else:

    decision = "LICIT"
    risk = "LOW ✅"


# --------------------------------------------------
# 8. Display result
# --------------------------------------------------

print("\n========================================")
print(" TRANSACTION ANALYSIS")
print("========================================")

print(
    f"\nTransaction ID : {tx_id}"
)

print(
    f"Time Step      : "
    f"{transaction['time_step'].iloc[0]}"
)

print(
    f"Fraud Probability : "
    f"{probability_percent:.2f}%"
)

print(
    f"Risk Level        : {risk}"
)

print(
    f"Decision           : {decision}"
)

print(
    f"Threshold          : {threshold}"
)

print("\n========================================")
print(" Analysis Completed")
print("========================================")