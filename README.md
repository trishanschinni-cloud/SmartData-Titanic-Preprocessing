# SmartData – Intelligent Data Cleaning and Preprocessing Pipeline

## 🚀 Live Dashboard

Explore the interactive SmartData dashboard:

**[Click here to view the Live Dashboard](https://smartdata-titanic-preprocessing-aedxgidvkykdwcl2r46xjg.streamlit.app/)**

## Project Overview
SmartData is a Python-based data cleaning and preprocessing project developed using the Titanic dataset. It transforms raw data into a clean, structured, and analysis-ready dataset by applying different preprocessing techniques.

The project focuses on improving data quality through missing value handling, categorical encoding, outlier removal, feature engineering, and feature scaling.


## Objectives
- Identify and handle missing values.
- Detect and remove duplicate records.
- Convert categorical data into numerical format.
- Detect and remove numerical outliers using the IQR method.
- Create meaningful features from existing columns.
- Apply Standard Scaling and Min-Max Scaling.
- Generate visualizations and a data quality report.
- Automate the complete preprocessing workflow.

## Technologies Used
- Python 3.11
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Dataset
**Dataset:** Titanic Dataset

**Original dataset dimensions:** 891 rows × 12 columns

The dataset contains passenger information such as age, gender, passenger class, fare, family details, and survival status.

## Project Workflow

1. **Data Cleaning (`clean_data.py`)**
   - Identifies missing values.
   - Fills missing Age values using the median.
   - Fills missing Embarked values using the mode.
   - Removes the Cabin column due to extensive missing values.
   - Checks for duplicate records.

2. **Data Encoding (`encode_data.py`)**
   - Converts Sex into numerical values.
   - Applies one-hot encoding to the Embarked column.

3. **Outlier Detection and Removal (`outlier_detection.py`)**
   - Detects outliers in Age and Fare.
   - Uses the Interquartile Range (IQR) method.
   - Removes records outside the calculated limits.

4. **Feature Engineering (`feature_engineering.py`)**
   - Creates FamilySize.
   - Creates IsAlone.
   - Creates FamilyCategory.

5. **Feature Scaling (`scale_data.py`)**
   - Applies StandardScaler.
   - Applies MinMaxScaler.
   - Saves separate scaled datasets.

6. **Data Visualization (`visualization.py`)**
   - Generates missing value heatmaps.
   - Creates fare distribution boxplots.
   - Generates correlation heatmaps.
   - Visualizes survival by passenger class.
   - Displays age and family category distributions.

7. **Data Quality Report (`data_quality_report.py`)**
   - Compares original and processed datasets.
   - Reports missing values and records removed.
   - Displays final dataset statistics.

## Project Structure

```text
SmartData_Titanic_Preprocessing/
│
├── data/
├── outputs/
├── clean_data.py
├── encode_data.py
├── outlier_detection.py
├── feature_engineering.py
├── scale_data.py
├── visualization.py
├── data_quality_report.py
├── run_all.py
├── requirements.txt
└── README.md
```

## Installation and Execution

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the complete preprocessing pipeline:

```bash
python run_all.py
```

## Results

| Description | Result |
|---|---:|
| Original records | 891 |
| Missing values handled | 866 |
| Cleaned records | 891 |
| Records removed during outlier filtering | 173 |
| Final records retained | 718 |
| Final dataset columns | 16 |
| New features created | 3 |
| Scaling techniques | 2 |

**Final dataset:** 718 rows × 16 columns.

The pipeline generates cleaned, encoded, outlier-filtered, feature-engineered, and scaled datasets, along with visualizations and a data quality report.

## Conclusion

The SmartData project demonstrates a complete data preprocessing workflow using Python. It improves data quality, transforms categorical variables, handles outliers, creates meaningful features, and prepares datasets for further analysis or future machine learning applications.

**Note:** This project focuses on data cleaning and preprocessing. It does not include training a machine learning model.

## Developed By
**Trisha N S**  
B.Tech – Computer Science and Engineering (AI & ML)

## Interactive Dashboard

An interactive dashboard developed using Streamlit and Plotly to visualize the Titanic data preprocessing results.

### Dashboard Features
- Dataset Overview
- Data Quality Analysis
- Outlier Analysis
- Feature Analysis
- Data Explorer
- Pipeline Summary

### Run the Dashboard

Install the dependencies:

```bash
pip install -r requirements.txt
```

Start the dashboard:

```bash
streamlit run app.py
```

The dashboard opens locally in your web browser at `http://localhost:8501`.

**Technology:** Python, Streamlit, Pandas, Plotly.
