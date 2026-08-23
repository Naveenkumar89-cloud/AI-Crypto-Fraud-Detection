import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt


print("Loading trained model...")

# --------------------------------------------------
# 1. Load time-based Random Forest model
# --------------------------------------------------

model = joblib.load(
    "models/random_forest_time_based.pkl"
)

print("Model loaded successfully!")


# --------------------------------------------------
# 2. Feature names
# --------------------------------------------------

feature_columns = [
    f"feature_{i}"
    for i in range(1, 166)
]


# --------------------------------------------------
# 3. Get feature importance
# --------------------------------------------------

importance = model.feature_importances_


# --------------------------------------------------
# 4. Create DataFrame
# --------------------------------------------------

importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": importance
})


# --------------------------------------------------
# 5. Sort by importance
# --------------------------------------------------

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)


# --------------------------------------------------
# 6. Display top 20 features
# --------------------------------------------------

print("\nTop 20 Important Features:")
print("--------------------------------")

print(
    importance_df.head(20).to_string(
        index=False
    )
)


# --------------------------------------------------
# 7. Save feature importance
# --------------------------------------------------

os.makedirs(
    "reports",
    exist_ok=True
)

importance_df.to_csv(
    "reports/feature_importance.csv",
    index=False
)


# --------------------------------------------------
# 8. Plot top 20
# --------------------------------------------------

top20 = importance_df.head(20)

plt.figure(figsize=(10, 7))

plt.barh(
    top20["Feature"][::-1],
    top20["Importance"][::-1]
)

plt.xlabel("Importance")
plt.ylabel("Feature")

plt.title(
    "Top 20 Features - Random Forest"
)

plt.tight_layout()

plt.savefig(
    "reports/feature_importance.png",
    dpi=300
)

plt.close()


print("\nFeature importance saved:")
print("reports/feature_importance.csv")
print("reports/feature_importance.png")

print("\nDone! 🚀")