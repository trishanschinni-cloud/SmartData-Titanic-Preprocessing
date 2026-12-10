
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load outlier-free dataset
df = pd.read_csv("data/outlier_free_titanic.csv")

# Feature Engineering

# Create FamilySize
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# Create IsAlone
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# Create FamilyCategory
def family_category(size):
    if size == 1:
        return "Alone"
    elif size <= 4:
        return "Small Family"
    else:
        return "Large Family"

df["FamilyCategory"] = df["FamilySize"].apply(family_category)

# Display results
print("\nFEATURE ENGINEERING RESULTS")
print(df[["SibSp", "Parch", "FamilySize",
          "IsAlone", "FamilyCategory"]].head(10))

print("\nFamily Category Distribution:")
print(df["FamilyCategory"].value_counts())

# Visualize family categories
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="FamilyCategory")
plt.title("Family Category Distribution")
plt.xlabel("Family Category")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig("outputs/family_category_distribution.png",
            bbox_inches="tight")
plt.close()

# Save feature-engineered dataset
df.to_csv("data/feature_engineered_titanic.csv", index=False)

print("\nFinal dataset shape:", df.shape)
print("Feature-engineered dataset saved successfully!")
