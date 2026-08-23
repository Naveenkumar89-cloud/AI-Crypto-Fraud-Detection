import pandas as pd
from sklearn.model_selection import train_test_split

print("Loading dataset...")

# --------------------------------------------------
# 1. Load feature dataset
# --------------------------------------------------

features = pd.read_csv(
    "data/elliptic_txs_features.csv",
    header=None
)

# Assign proper column names
columns = ["txId", "time_step"]

columns += [
    f"feature_{i}"
    for i in range(1, 166)
]

features.columns = columns


# --------------------------------------------------
# 2. Load class labels
# --------------------------------------------------

classes = pd.read_csv(
    "data/elliptic_txs_classes.csv"
)


# --------------------------------------------------
# 3. Merge features and classes
# --------------------------------------------------

dataset = features.merge(
    classes,
    on="txId",
    how="left"
)


# --------------------------------------------------
# 4. Keep only labeled transactions
# --------------------------------------------------

dataset = dataset[
    dataset["class"].isin(["1", "2"])
].copy()


# --------------------------------------------------
# 5. Convert labels
#
# 0 = Licit
# 1 = Illicit
# --------------------------------------------------

dataset["class"] = dataset["class"].map({
    "2": 0,
    "1": 1
})


# --------------------------------------------------
# 6. Create X and y
# --------------------------------------------------

# For our first baseline model, use only the
# 165 transaction features.
# txId is only an identifier.
# time_step is kept separately for later experiments.

feature_columns = [
    f"feature_{i}"
    for i in range(1, 166)
]

X = dataset[feature_columns]

y = dataset["class"]


print("\nX Shape:")
print(X.shape)

print("\ny Shape:")
print(y.shape)


# --------------------------------------------------
# 7. Split into training and testing data
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("\nTraining Data:")
print(X_train.shape)

print("\nTesting Data:")
print(X_test.shape)

print("\nTraining Class Distribution:")
print(y_train.value_counts())

print("\nTesting Class Distribution:")
print(y_test.value_counts())