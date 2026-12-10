
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create outputs folder
os.makedirs("outputs", exist_ok=True)

# Load original and processed datasets
original_df = pd.read_csv("data/titanic.csv")
cleaned_df = pd.read_csv("data/cleaned_titanic.csv")
final_df = pd.read_csv("data/feature_engineered_titanic.csv")

# 1. Missing Values Heatmap (Original Dataset)
plt.figure(figsize=(10, 5))
sns.heatmap(original_df.isnull(), cbar=False, cmap="viridis")
plt.title("Missing Values Before Cleaning")
plt.tight_layout()
plt.savefig("outputs/missing_values_heatmap.png", bbox_inches="tight")
plt.close()

# 2. Fare Boxplot (Cleaned Dataset)
plt.figure(figsize=(7, 4))
sns.boxplot(x=cleaned_df["Fare"])
plt.title("Fare Distribution After Missing Value Cleaning")
plt.tight_layout()
plt.savefig("outputs/fare_boxplot.png", bbox_inches="tight")
plt.close()

# 3. Correlation Heatmap (Cleaned Dataset)
plt.figure(figsize=(10, 7))
sns.heatmap(
    cleaned_df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap After Cleaning")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png", bbox_inches="tight")
plt.close()

# 4. Survival by Passenger Class
plt.figure(figsize=(8, 5))
sns.barplot(data=original_df, x="Pclass", y="Survived")
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Average Survival Rate")
plt.tight_layout()
plt.savefig("outputs/survival_by_class.png", bbox_inches="tight")
plt.close()

# 5. Overall Data Analysis
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.countplot(data=original_df, x="Survived", ax=axes[0])
axes[0].set_title("Passenger Survival Count")
axes[0].set_xlabel("Survived (0 = No, 1 = Yes)")

sns.histplot(data=cleaned_df, x="Age", bins=20, kde=True, ax=axes[1])
axes[1].set_title("Passenger Age Distribution")
axes[1].set_xlabel("Age")

plt.tight_layout()
plt.savefig("outputs/data_analysis.png", bbox_inches="tight")
plt.close()

# 6. Family Category Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=final_df, x="FamilyCategory",
              order=["Alone", "Small Family", "Large Family"])
plt.title("Family Category Distribution")
plt.xlabel("Family Category")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig("outputs/family_category_distribution.png", bbox_inches="tight")
plt.close()

print("\nALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
print("\nGenerated files:")
print("1. missing_values_heatmap.png")
print("2. fare_boxplot.png")
print("3. correlation_heatmap.png")
print("4. survival_by_class.png")
print("5. data_analysis.png")
print("6. family_category_distribution.png")

print("\nCheck the outputs folder.")
