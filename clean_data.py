
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load original dataset
df = pd.read_csv("data/titanic.csv")

# BEFORE DATA CLEANING
original_rows = df.shape[0]
original_columns = df.shape[1]
original_missing = df.isnull().sum().sum()
original_duplicates = df.duplicated().sum()

print("\nBEFORE DATA CLEANING")
print("Total Rows:", original_rows)
print("Total Columns:", original_columns)
print("Missing Values:", original_missing)
print("Duplicate Rows:", original_duplicates)

# Missing values before cleaning
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# EXTRA 1: Missing Values Visualization
plt.figure(figsize=(10, 5))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Missing Values Before Cleaning")
plt.show()

# Fill Age with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill Embarked with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin column due to excessive missing values
df.drop(columns=["Cabin"], inplace=True)

# Remove duplicate records
df.drop_duplicates(inplace=True)

# EXTRA 2: Outlier Detection using IQR
Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)
IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

outliers = df[(df["Fare"] < lower_limit) | (df["Fare"] > upper_limit)]

print("\nOutliers detected in Fare:", len(outliers))

# EXTRA 3: Outlier Boxplot
plt.figure(figsize=(7, 4))
sns.boxplot(x=df["Fare"])
plt.title("Fare Outlier Detection")
plt.show()

# EXTRA 4: Correlation Heatmap
plt.figure(figsize=(9, 6))
sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Heatmap")
plt.show()

# Missing values after cleaning
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# AFTER DATA CLEANING
print("\nAFTER DATA CLEANING")
print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])
print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Rows:", df.duplicated().sum())

# EXTRA 5: Data Quality Report
print("\n========== DATA QUALITY REPORT ==========")
print("Rows removed:", original_rows - df.shape[0])
print("Missing values handled:", original_missing - df.isnull().sum().sum())
print("Duplicate rows removed:", original_duplicates - df.duplicated().sum())
print("Outliers detected:", len(outliers))
print("Final columns:", df.shape[1])
print("=========================================")

# Save cleaned dataset
df.to_csv("data/cleaned_titanic.csv", index=False)

print("\nCleaned dataset saved successfully!")
print("Final dataset shape:", df.shape)
