import pandas as pd

file_path = "data/elliptic_txs_features.csv"

# Read only the first 5 rows
features = pd.read_csv(file_path, nrows=5)

print("First 5 Rows:")
print(features)

print("\nDataset Column Count:")
print(len(features.columns))

print("\nColumn Names:")
print(features.columns.tolist())

print("\nData Types:")
print(features.dtypes.value_counts())