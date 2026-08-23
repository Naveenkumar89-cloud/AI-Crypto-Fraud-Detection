import pandas as pd

print("Loading features...")

features = pd.read_csv(
    "data/elliptic_txs_features.csv",
    header=None
)

# The first two columns are txId and time_step
features.columns = (
    ["txId", "time_step"]
    + [f"feature_{i}" for i in range(1, 166)]
)

print("\nTime-step distribution:")
print(features["time_step"].value_counts().sort_index())

print("\nMinimum time step:")
print(features["time_step"].min())

print("\nMaximum time step:")
print(features["time_step"].max())