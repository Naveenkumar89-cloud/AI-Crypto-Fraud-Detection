import pandas as pd

# Load transaction classes
classes = pd.read_csv("data/elliptic_txs_classes.csv")

print("Dataset Shape:")
print(classes.shape)

print("\nFirst 5 Rows:")
print(classes.head())

print("\nColumn Names:")
print(classes.columns)

print("\nClass Distribution:")
print(classes["class"].value_counts())