import pandas as pd

print("Loading merged dataset...")

# Load the features
features = pd.read_csv(
    "data/elliptic_txs_features.csv",
    header=None
)

# Assign column names
columns = ["txId", "time_step"]

columns += [
    f"feature_{i}"
    for i in range(1, 166)
]

features.columns = columns

# Load classes
classes = pd.read_csv(
    "data/elliptic_txs_classes.csv"
)

# Merge
dataset = features.merge(
    classes,
    on="txId",
    how="left"
)

print("Original dataset shape:")
print(dataset.shape)

# Remove unknown transactions
dataset = dataset[
    dataset["class"].isin(["1", "2"])
].copy()

print("\nAfter removing unknown transactions:")
print(dataset.shape)

# Convert labels
# 2 = Licit -> 0
# 1 = Illicit -> 1

dataset["class"] = dataset["class"].map({
    "2": 0,
    "1": 1
})

print("\nNew class distribution:")
print(dataset["class"].value_counts())

print("\nFinal dataset preview:")
print(dataset.head())