
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# Dashboard configuration
st.set_page_config(
    page_title="SmartData Dashboard",
    page_icon="📊",
    layout="wide"
)

# Project paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

# Load datasets
@st.cache_data
def load_data(filename):
    return pd.read_csv(DATA_DIR / filename)

try:
    original = load_data("titanic.csv")
    cleaned = load_data("cleaned_titanic.csv")
    encoded = load_data("encoded_titanic.csv")
    outlier_free = load_data("outlier_free_titanic.csv")
    featured = load_data("feature_engineered_titanic.csv")
    standard = load_data("standard_scaled_titanic.csv")
    minmax = load_data("minmax_scaled_titanic.csv")

except FileNotFoundError as e:
    st.error(f"Dataset file not found: {e}")
    st.info("Check that all processed CSV files are inside the data folder.")
    st.stop()

# Header
st.title("📊 SmartData – Intelligent Data Cleaning Dashboard")
st.markdown(
    "### Titanic Dataset | Data Cleaning & Preprocessing Analysis"
)
st.divider()

# Sidebar
st.sidebar.title("SmartData Navigation")
page = st.sidebar.radio(
    "Select Dashboard Section",
    [
        "Overview",
        "Data Quality Analysis",
        "Outlier Analysis",
        "Feature Analysis",
        "Data Explorer",
        "Pipeline Summary"
    ]
)

# Overview
if page == "Overview":

    st.subheader("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Original Records", len(original))
    col2.metric("Final Records", len(featured))
    col3.metric(
        "Missing Values Handled",
        int(original.isnull().sum().sum() -
            cleaned.isnull().sum().sum())
    )
    col4.metric(
        "Outliers Removed",
        len(cleaned) - len(outlier_free)
    )

    st.divider()

    st.subheader("Dataset Transformation")

    stages = pd.DataFrame({
        "Stage": [
            "Original",
            "Cleaned",
            "Outlier Free",
            "Feature Engineered"
        ],
        "Records": [
            len(original),
            len(cleaned),
            len(outlier_free),
            len(featured)
        ]
    })

    fig = px.bar(
        stages,
        x="Stage",
        y="Records",
        color="Stage",
        text="Records",
        title="Records Across Preprocessing Stages"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.success(
        "Complete preprocessing pipeline executed successfully!"
    )

# Data Quality Analysis
elif page == "Data Quality Analysis":

    st.subheader("Data Quality Analysis")

    missing = original.isnull().sum().reset_index()
    missing.columns = ["Column", "Missing Values"]
    missing = missing[missing["Missing Values"] > 0]

    fig = px.bar(
        missing,
        x="Column",
        y="Missing Values",
        color="Missing Values",
        title="Missing Values Before Cleaning",
        text="Missing Values"
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    col1.metric(
        "Missing Before Cleaning",
        int(original.isnull().sum().sum())
    )

    col2.metric(
        "Missing After Cleaning",
        int(cleaned.isnull().sum().sum())
    )

    st.subheader("Missing Values by Column")
    st.dataframe(missing, use_container_width=True)

# Outlier Analysis
elif page == "Outlier Analysis":

    st.subheader("Outlier Detection and Removal")

    comparison = pd.concat([
        encoded[["Age", "Fare"]].assign(Stage="Before Removal"),
        outlier_free[["Age", "Fare"]].assign(Stage="After Removal")
    ])

    selected_column = st.selectbox(
        "Select numerical feature",
        ["Age", "Fare"]
    )

    fig = px.box(
        comparison,
        x="Stage",
        y=selected_column,
        color="Stage",
        title=f"{selected_column} Before and After Outlier Removal"
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2, col3 = st.columns(3)

    col1.metric("Original Records", len(encoded))
    col2.metric("Remaining Records", len(outlier_free))
    col3.metric(
        "Removed Records",
        len(encoded) - len(outlier_free)
    )

    st.info("Outliers were detected and filtered using the IQR method.")

# Feature Analysis
elif page == "Feature Analysis":

    st.subheader("Feature Engineering Analysis")

    family_counts = (
        featured["FamilyCategory"]
        .value_counts()
        .reset_index()
    )
    family_counts.columns = ["Family Category", "Passengers"]

    fig = px.pie(
        family_counts,
        names="Family Category",
        values="Passengers",
        title="Family Category Distribution",
        hole=0.4
    )
    st.plotly_chart(fig, use_container_width=True)

    fig = px.histogram(
        featured,
        x="FamilySize",
        color="FamilyCategory",
        title="Passenger Family Size Distribution",
        nbins=10
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("New Features Created")
    st.write("- FamilySize")
    st.write("- IsAlone")
    st.write("- FamilyCategory")

    st.subheader("Survival Rate by Passenger Class")

    survival = (
        original.groupby("Pclass")["Survived"]
        .mean()
        .reset_index()
    )
    survival["Pclass"] = survival["Pclass"].astype(str)

    fig = px.bar(
        survival,
        x="Pclass",
        y="Survived",
        text="Survived",
        title="Survival Rate by Passenger Class",
        labels={
            "Pclass": "Passenger Class",
            "Survived": "Survival Rate"
        }
    )
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

# Data Explorer
elif page == "Data Explorer":

    st.subheader("Explore Processed Datasets")

    datasets = {
        "Original Dataset": original,
        "Cleaned Dataset": cleaned,
        "Encoded Dataset": encoded,
        "Outlier-Free Dataset": outlier_free,
        "Feature-Engineered Dataset": featured,
        "Standard Scaled Dataset": standard,
        "Min-Max Scaled Dataset": minmax
    }

    selected = st.selectbox(
        "Choose a dataset",
        list(datasets.keys())
    )

    df = datasets[selected]

    st.write("Dataset Shape:", df.shape)

    search_column = st.selectbox(
        "Filter by column",
        ["None"] + list(df.columns)
    )

    if search_column != "None":
        search_value = st.text_input("Enter a value to filter")

        if search_value:
            df = df[
                df[search_column].astype(str)
                .str.contains(search_value, case=False, na=False)
            ]

    st.dataframe(df, use_container_width=True)

    st.download_button(
        "Download Selected Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="smartdata_dataset.csv",
        mime="text/csv"
    )

# Pipeline Summary
elif page == "Pipeline Summary":

    st.subheader("SmartData Preprocessing Pipeline")

    stages = [
        ("1. Data Cleaning", "Missing values handled and Cabin removed."),
        ("2. Data Encoding", "Categorical features converted into numerical form."),
        ("3. Outlier Removal", "Age and Fare outliers filtered using IQR."),
        ("4. Feature Engineering", "Three new family-related features created."),
        ("5. Feature Scaling", "StandardScaler and MinMaxScaler applied."),
        ("6. Visualization", "Graphs generated for data analysis."),
        ("7. Quality Report", "Final data quality report generated.")
    ]

    for title, description in stages:
        st.success(f"**{title}** — {description}")

    st.divider()

    st.subheader("Final Dataset Statistics")

    st.write("Final Dataset Shape:", featured.shape)
    st.write("Total Numerical Columns:",
             len(featured.select_dtypes(include="number").columns))
    st.write("Total Missing Values:",
             int(featured.isnull().sum().sum()))

    st.info(
        "SmartData prepares clean and structured data "
        "for future analysis and machine learning applications."
    )

# Footer
st.divider()
st.caption("SmartData | Developed by Trisha N S | Python, Pandas, Streamlit")
