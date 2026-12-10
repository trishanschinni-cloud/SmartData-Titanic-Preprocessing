
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Load feature-engineered dataset
df = pd.read_csv("data/feature_engineered_titanic.csv")

# Select numerical features for scaling
numerical_columns = [
    "Age",
    "Fare",
    "SibSp",
    "Parch",
    "FamilySize"
]

# Standard Scaling
standard_df = df.copy()

standard_scaler = StandardScaler()

standard_df[numerical_columns] = standard_scaler.fit_transform(
    standard_df[numerical_columns]
)

standard_df.to_csv(
    "data/standard_scaled_titanic.csv",
    index=False
)

print("\nSTANDARD SCALING COMPLETED!")
print(standard_df[numerical_columns].head())

# Min-Max Scaling
minmax_df = df.copy()

minmax_scaler = MinMaxScaler()

minmax_df[numerical_columns] = minmax_scaler.fit_transform(
    minmax_df[numerical_columns]
)

minmax_df.to_csv(
    "data/minmax_scaled_titanic.csv",
    index=False
)

print("\nMIN-MAX SCALING COMPLETED!")
print(minmax_df[numerical_columns].head())

print("\nBoth scaling techniques completed successfully!")
print("Standard scaled dataset:", standard_df.shape)
print("Min-Max scaled dataset:", minmax_df.shape)
