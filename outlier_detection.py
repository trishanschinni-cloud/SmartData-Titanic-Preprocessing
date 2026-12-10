
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output folders if they do not exist
os.makedirs("outputs", exist_ok=True)
os.makedirs("data", exist_ok=True)

# Load encoded dataset
df = pd.read_csv("data/encoded_titanic.csv")

# Select numerical columns
columns = ["Age", "Fare"]

# Display boxplots before removing outliers
plt.figure(figsize=(10, 5))

for i, col in enumerate(columns):
    plt.subplot(1, 2, i + 1)
    sns.boxplot(y=df[col])
    plt.title(f"{col} Before Outlier Removal")

plt.tight_layout()
plt.savefig("outputs/outliers_before.png", bbox_inches="tight")
plt.close()

# Detect and remove outliers using IQR
cleaned_df = df.copy()

for col in columns:

    Q1 = cleaned_df[col].quantile(0.25)
    Q3 = cleaned_df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = (
        (cleaned_df[col] < lower_limit) |
        (cleaned_df[col] > upper_limit)
    )

    print(f"\n{col} outliers detected: {outliers.sum()}")

    cleaned_df = cleaned_df[
        (cleaned_df[col] >= lower_limit) &
        (cleaned_df[col] <= upper_limit)
    ]

# Display boxplots after removal
plt.figure(figsize=(10, 5))

for i, col in enumerate(columns):
    plt.subplot(1, 2, i + 1)
    sns.boxplot(y=cleaned_df[col])
    plt.title(f"{col} After Outlier Removal")

plt.tight_layout()
plt.savefig("outputs/outliers_after.png", bbox_inches="tight")
plt.close()

# Save outlier-free dataset
cleaned_df.to_csv("data/outlier_free_titanic.csv", index=False)

# Display summary
print("\n========== OUTLIER REMOVAL SUMMARY ==========")

print("Original records:", len(df))
print("Remaining records:", len(cleaned_df))
print("Removed records:", len(df) - len(cleaned_df))

print("Original dataset shape:", df.shape)
print("Outlier-free dataset shape:", cleaned_df.shape)

retained_percentage = (len(cleaned_df) / len(df)) * 100

print("Records retained:", round(retained_percentage, 2), "%")

print("\nOutlier detection completed successfully!")
print("Dataset saved: data/outlier_free_titanic.csv")
print("Graphs saved in outputs folder.")
