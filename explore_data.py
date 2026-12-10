
import pandas as pd

# Load original dataset
df = pd.read_csv("data/titanic.csv")

# 1. Display dataset information
print("DATASET INFORMATION")
print(df.info())

# 2. Check dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# 3. Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# 4. Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# 5. Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())

# 6. Display column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())
