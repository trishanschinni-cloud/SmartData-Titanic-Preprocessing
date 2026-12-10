
import pandas as pd
import os

# Create outputs folder
os.makedirs("outputs", exist_ok=True)

# Load datasets
original_df = pd.read_csv("data/titanic.csv")
cleaned_df = pd.read_csv("data/cleaned_titanic.csv")
outlier_df = pd.read_csv("data/outlier_free_titanic.csv")
feature_df = pd.read_csv("data/feature_engineered_titanic.csv")
standard_df = pd.read_csv("data/standard_scaled_titanic.csv")
minmax_df = pd.read_csv("data/minmax_scaled_titanic.csv")

# Generate report
report = []

report.append("SMARTDATA - FINAL DATA QUALITY REPORT")
report.append("=" * 50)

# Original Dataset
report.append("\n1. ORIGINAL DATASET")
report.append(f"Rows: {original_df.shape[0]}")
report.append(f"Columns: {original_df.shape[1]}")
report.append(f"Missing Values: {original_df.isnull().sum().sum()}")
report.append(f"Duplicate Rows: {original_df.duplicated().sum()}")

# Cleaned Dataset
report.append("\n2. CLEANED DATASET")
report.append(f"Rows: {cleaned_df.shape[0]}")
report.append(f"Columns: {cleaned_df.shape[1]}")
report.append(f"Missing Values: {cleaned_df.isnull().sum().sum()}")
report.append(f"Duplicate Rows: {cleaned_df.duplicated().sum()}")

# Outlier-free Dataset
report.append("\n3. OUTLIER-FREE DATASET")
report.append(f"Rows: {outlier_df.shape[0]}")
report.append(f"Columns: {outlier_df.shape[1]}")
report.append(f"Records Removed: {len(cleaned_df) - len(outlier_df)}")

# Feature Engineered Dataset
report.append("\n4. FEATURE-ENGINEERED DATASET")
report.append(f"Rows: {feature_df.shape[0]}")
report.append(f"Columns: {feature_df.shape[1]}")
report.append("New Features: FamilySize, IsAlone, FamilyCategory")

# Standard Scaled Dataset
report.append("\n5. STANDARD SCALED DATASET")
report.append(f"Rows: {standard_df.shape[0]}")
report.append(f"Columns: {standard_df.shape[1]}")

# MinMax Scaled Dataset
report.append("\n6. MIN-MAX SCALED DATASET")
report.append(f"Rows: {minmax_df.shape[0]}")
report.append(f"Columns: {minmax_df.shape[1]}")

# Data Quality Improvement
report.append("\n7. DATA QUALITY IMPROVEMENT")
report.append(
    f"Missing Values Handled: "
    f"{original_df.isnull().sum().sum() - cleaned_df.isnull().sum().sum()}"
)
report.append(
    f"Total Records Removed During Outlier Filtering: "
    f"{len(cleaned_df) - len(outlier_df)}"
)
report.append(
    f"Final Records Retained: {len(feature_df)}"
)
report.append(
    f"Final Features: {feature_df.shape[1]}"
)

# Missing values by original column
report.append("\n8. ORIGINAL MISSING VALUES BY COLUMN")
report.append(str(original_df.isnull().sum()))

# Final dataset numerical statistics
report.append("\n9. FINAL DATASET NUMERICAL STATISTICS")
report.append(str(feature_df.describe(include="all")))

report.append("\nFINAL DATA QUALITY REPORT GENERATED SUCCESSFULLY!")

# Save report
with open("outputs/data_quality_report.txt", "w") as file:
    file.write("\n".join(report))

print("\n".join(report))

print("\nReport saved successfully!")
print("Location: outputs/data_quality_report.txt")
