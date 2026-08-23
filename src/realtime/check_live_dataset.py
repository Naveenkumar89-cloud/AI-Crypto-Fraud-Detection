import pandas as pd

print("========================================")
print(" CHECKING LIVE BITCOIN DATASET")
print("========================================")

file_path = "data/live_bitcoin_transactions.csv"

print("\nLoading dataset...")

df = pd.read_csv(file_path)

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate TXIDs:")
print(df["txid"].duplicated().sum())

print("\nBasic Statistics:")
print(df.describe())

print("\nFirst 10 Transactions:")
print(df.head(10).to_string(index=False))

print("\n========================================")
print(" DATASET CHECK COMPLETED")
print("========================================")