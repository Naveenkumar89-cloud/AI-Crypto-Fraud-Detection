import pandas as pd

print("Loading features...")

# The features CSV does not contain column names
features = pd.read_csv(
    "data/elliptic_txs_features.csv",
    header=None
)

print("Features loaded:", features.shape)

# Create proper column names
feature_columns = ["txId", "time_step"]

feature_columns += [
    f"feature_{i}"
    for i in range(1, 166)
]

features.columns = feature_columns

print("\nFeatures columns:", len(features.columns))

print("\nLoading classes...")

classes = pd.read_csv(
    "data/elliptic_txs_classes.csv"
)

print("Classes loaded:", classes.shape)

print("\nMerging datasets...")

dataset = features.merge(
    classes,
    on="txId",
    how="left"
)

print("\nMerged dataset shape:")
print(dataset.shape)

print("\nClass distribution:")
print(dataset["class"].value_counts())

print("\nFirst 5 rows:")
print(dataset.head())