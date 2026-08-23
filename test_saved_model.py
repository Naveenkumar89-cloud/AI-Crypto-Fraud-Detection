import pandas as pd
import joblib

# Load trained model
model = joblib.load(
    "models/bitcoin_isolation_forest.pkl"
)

# Load training results
df = pd.read_csv(
    "reports/live_anomaly_results.csv"
)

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

# Take one transaction that the model already marked as anomaly
anomaly = df[
    df["anomaly_prediction"] == -1
].iloc[[0]]

features = anomaly[feature_columns]

prediction = model.predict(features)[0]
score = model.decision_function(features)[0]

print("\n================================")
print(" LIVE MODEL ANOMALY TEST")
print("================================")

print("TXID:", anomaly.iloc[0]["txid"])
print("Prediction:", prediction)
print("Anomaly Score:", score)

if prediction == -1:
    print("🔴 ANOMALY DETECTED")
else:
    print("🟢 NORMAL")