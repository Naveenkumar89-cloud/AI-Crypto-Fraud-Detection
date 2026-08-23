import pandas as pd

print("========================================")
print(" FINDING ILLICIT TRANSACTION")
print("========================================")

print("\nLoading classes...")

classes = pd.read_csv(
    "data/elliptic_txs_classes.csv"
)

print("Classes loaded:", classes.shape)

# Keep only known transactions
classes = classes[
    classes["class"].isin(["1", "2", 1, 2])
].copy()

# Convert class labels
classes["class"] = classes["class"].astype(int)

print("\nClass distribution:")
print(classes["class"].value_counts())

# Find illicit transactions
illicit = classes[
    classes["class"] == 1
]

print("\nTotal illicit transactions:", len(illicit))

print("\nFirst 10 ILLICIT transactions:")

print(
    illicit[
        ["txId", "class"]
    ].head(10)
)

# Select first illicit transaction
transaction = illicit.iloc[0]

print("\n========================================")
print(" TEST TRANSACTION")
print("========================================")

print("Transaction ID:", transaction["txId"])
print("Actual Class:", transaction["class"])

print("\nUse this Transaction ID with")
print("predict_transaction.py")