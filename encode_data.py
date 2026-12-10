import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/cleaned_titanic.csv")

# Encode Sex
df["Sex"] = df["Sex"].map({
    "male": 1,
    "female": 0
})

# Encode Embarked
df = pd.get_dummies(
    df,
    columns=["Embarked"],
    dtype=int
)

# Save encoded dataset
df.to_csv("data/encoded_titanic.csv", index=False)

print("Feature encoding completed!")
print(df.head())