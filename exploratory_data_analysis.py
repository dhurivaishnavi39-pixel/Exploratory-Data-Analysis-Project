
# EXPLORATORY DATA ANALYSIS (EDA) PROJECT
# Dataset: Titanic Passenger Dataset

import os
import urllib.request
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

# 1. Create output folder
OUTPUT_DIR = "eda_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS PROJECT")
print("=" * 60)

# 2. Load dataset
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
dataset_path = os.path.join(OUTPUT_DIR, "titanic_dataset.csv")

print("\nDownloading dataset...")
urllib.request.urlretrieve(url, dataset_path)

df = pd.read_csv(dataset_path)

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)

# 3. Initial data exploration
print("\nFIRST FIVE ROWS")
print(df.head())

print("\nDATASET INFORMATION")
df.info()

print("\nSTATISTICAL SUMMARY")
print(df.describe(include="all").to_string())

# 4. Missing values and duplicates
print("\nMISSING VALUES")
missing_values = df.isnull().sum()
print(missing_values)

print("\nDUPLICATE ROWS:", df.duplicated().sum())

missing_summary = pd.DataFrame({
    "Column": df.columns,
    "Missing Values": df.isnull().sum().values,
    "Missing Percentage": (
        df.isnull().mean().values * 100
    ).round(2)
})

missing_summary.to_csv(
    os.path.join(OUTPUT_DIR, "missing_values_summary.csv"),
    index=False
)

# 5. Numerical statistical analysis
numeric_df = df.select_dtypes(include=np.number)

statistics = pd.DataFrame({
    "Mean": numeric_df.mean(),
    "Median": numeric_df.median(),
    "Standard Deviation": numeric_df.std(),
    "Minimum": numeric_df.min(),
    "Maximum": numeric_df.max(),
    "Variance": numeric_df.var()
})

statistics = statistics.round(2)

print("\nNUMERICAL STATISTICAL ANALYSIS")
print(statistics)

statistics.to_csv(
    os.path.join(OUTPUT_DIR, "statistical_summary.csv")
)

# 6. Survival analysis
survival_counts = df["survived"].value_counts().sort_index()

print("\nSURVIVAL DISTRIBUTION")
print("Did not survive:", survival_counts.get(0, 0))
print("Survived:", survival_counts.get(1, 0))

survival_by_gender = df.groupby("sex")["survived"].mean() * 100
survival_by_class = df.groupby("pclass")["survived"].mean() * 100

print("\nSURVIVAL RATE BY GENDER (%)")
print(survival_by_gender.round(2))

print("\nSURVIVAL RATE BY PASSENGER CLASS (%)")
print(survival_by_class.round(2))

# 7. Correlation analysis
correlation = numeric_df.corr()

print("\nCORRELATION MATRIX")
print(correlation.round(2))

correlation.to_csv(
    os.path.join(OUTPUT_DIR, "correlation_matrix.csv")
)

# Identify strongest numerical correlations
correlation_pairs = (
    correlation.abs()
    .where(np.triu(np.ones(correlation.shape), k=1).astype(bool))
    .stack()
    .sort_values(ascending=False)
)

print("\nSTRONGEST NUMERICAL CORRELATIONS")
print(correlation_pairs.head(5).round(3))

# 8. Visualization 1: Survival distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="survived")
plt.title("Passenger Survival Distribution")
plt.xlabel("Survival (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "survival_distribution.png"))
plt.show()
plt.close()

# 9. Visualization 2: Age distribution
plt.figure(figsize=(7, 5))
sns.histplot(df["age"].dropna(), bins=25, kde=True)
plt.title("Distribution of Passenger Ages")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "age_distribution.png"))
plt.show()
plt.close()

# 10. Visualization 3: Survival by gender
plt.figure(figsize=(7, 5))
sns.barplot(data=df, x="sex", y="survived")
plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "survival_by_gender.png"))
plt.show()
plt.close()

# 11. Visualization 4: Survival by passenger class
plt.figure(figsize=(7, 5))
sns.barplot(data=df, x="pclass", y="survived")
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "survival_by_class.png"))
plt.show()
plt.close()

# 12. Visualization 5: Fare distribution and outliers
plt.figure(figsize=(7, 5))
sns.boxplot(x=df["fare"])
plt.title("Passenger Fare - Outlier Analysis")
plt.xlabel("Fare")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fare_boxplot.png"))
plt.show()
plt.close()

# 13. Visualization 6: Correlation heatmap
plt.figure(figsize=(9, 6))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"))
plt.show()
plt.close()

# 14. Visualization 7: Age and survival
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="survived", y="age")
plt.title("Age Distribution by Survival Status")
plt.xlabel("Survival (0 = No, 1 = Yes)")
plt.ylabel("Age")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "age_vs_survival.png"))
plt.show()
plt.close()

# 15. Visualization 8: Embarkation distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="embarked")
plt.title("Passenger Distribution by Embarkation Port")
plt.xlabel("Embarkation Port")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "embarkation_distribution.png"))
plt.show()
plt.close()

# 16. Identify influencing factors
influencing_factors = pd.DataFrame({
    "Factor": [
        "Gender",
        "Passenger Class",
        "Age",
        "Fare"
    ],
    "Analysis": [
        "Survival rates differ between male and female passengers.",
        "Survival rates vary across passenger classes.",
        "Age distributions can be compared between survivors and non-survivors.",
        "Passenger fares show variation and potential outliers."
    ]
})

print("\nKEY INFLUENCING FACTORS")
print(influencing_factors.to_string(index=False))

# 17. Generate structured EDA report
total_passengers = len(df)
survived_count = int(df["survived"].sum())
not_survived_count = total_passengers - survived_count

survival_percentage = (survived_count / total_passengers) * 100

female_survival = survival_by_gender.get("female", np.nan)
male_survival = survival_by_gender.get("male", np.nan)

first_class_survival = survival_by_class.get(1, np.nan)
second_class_survival = survival_by_class.get(2, np.nan)
third_class_survival = survival_by_class.get(3, np.nan)

report_path = os.path.join(OUTPUT_DIR, "EDA_Analysis_Report.txt")

with open(report_path, "w") as report:
    report.write("EXPLORATORY DATA ANALYSIS REPORT\n")
    report.write("=" * 55 + "\n\n")

    report.write("1. INTRODUCTION\n")
    report.write(
        "This project explores the Titanic passenger dataset "
        "to identify patterns, trends and relationships among "
        "passenger characteristics and survival outcomes.\n\n"
    )

    report.write("2. DATASET OVERVIEW\n")
    report.write(f"Total records: {total_passengers}\n")
    report.write(f"Total columns: {df.shape[1]}\n")
    report.write(
        f"Duplicate rows: {df.duplicated().sum()}\n\n"
    )

    report.write("3. STATISTICAL SUMMARY\n")
    report.write(statistics.to_string())
    report.write("\n\n")

    report.write("4. MISSING VALUES\n")
    report.write(missing_summary.to_string(index=False))
    report.write("\n\n")

    report.write("5. SURVIVAL ANALYSIS\n")
    report.write(f"Survivors: {survived_count}\n")
    report.write(f"Non-survivors: {not_survived_count}\n")
    report.write(
        f"Overall survival rate: {survival_percentage:.2f}%\n"
    )
    report.write(
        f"Female survival rate: {female_survival:.2f}%\n"
    )
    report.write(
        f"Male survival rate: {male_survival:.2f}%\n"
    )
    report.write(
        f"First-class survival rate: {first_class_survival:.2f}%\n"
    )
    report.write(
        f"Second-class survival rate: {second_class_survival:.2f}%\n"
    )
    report.write(
        f"Third-class survival rate: {third_class_survival:.2f}%\n\n"
    )

    report.write("6. CORRELATION ANALYSIS\n")
    report.write(correlation.round(2).to_string())
    report.write("\n\n")

    report.write("Strongest numerical correlations:\n")
    report.write(correlation_pairs.head(5).round(3).to_string())
    report.write("\n\n")

    report.write("7. KEY FINDINGS\n")
    report.write(
        "- Survival outcomes differ by passenger gender.\n"
        "- Passenger class is associated with different survival rates.\n"
        "- Age distributions vary between survivors and non-survivors.\n"
        "- Fare values show variation and potential outliers.\n"
        "- Correlation analysis helps identify relationships "
        "between numerical variables.\n\n"
    )

    report.write("8. CONCLUSION\n")
    report.write(
        "The exploratory analysis reveals patterns in passenger "
        "survival associated with gender, passenger class, age "
        "and fare. Visualizations and statistical summaries "
        "provide a clearer understanding of the dataset. "
        "These are observational relationships and do not "
        "establish causation.\n"
    )

# 18. Save key findings separately
findings = pd.DataFrame({
    "Finding": [
        "Overall survival rate",
        "Female survival rate",
        "Male survival rate",
        "First-class survival rate",
        "Second-class survival rate",
        "Third-class survival rate"
    ],
    "Value (%)": [
        survival_percentage,
        female_survival,
        male_survival,
        first_class_survival,
        second_class_survival,
        third_class_survival
    ]
})

findings.to_csv(
    os.path.join(OUTPUT_DIR, "key_findings.csv"),
    index=False
)

# 19. Final output
print("\n" + "=" * 60)
print("EDA PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nOUTPUT FILES:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    print("-", filename)

print("\nAll reports, datasets and visualizations are saved in:")
print(OUTPUT_DIR)
