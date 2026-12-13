
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Load Titanic dataset
df = pd.read_csv("titanic.csv")

# Display first five rows
print("FIRST FIVE ROWS:")
print(df.head())

# Dataset information
print("\nDATASET INFORMATION:")
df.info()

# Dataset shape
print("\nDATASET SHAPE:")
print(df.shape)

# Column names
print("\nCOLUMN NAMES:")
print(df.columns)

# Summary statistics
print("\nSUMMARY STATISTICS:")
print(df.describe())

# Missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Summary statistics for numerical and categorical columns
print("\nCOMPLETE SUMMARY STATISTICS:")
print(df.describe(include="all"))

# Median of numerical columns
print("\nMEDIAN VALUES:")
print(df.median(numeric_only=True))

# Mode of all columns
print("\nMODE VALUES:")
print(df.mode().iloc[0])

# Create plots folder output files
import os
os.makedirs("plots", exist_ok=True)

# Histogram of numerical features
numeric_columns = ["Age", "Fare", "SibSp", "Parch"]

for column in numeric_columns:
    plt.figure(figsize=(7, 4))
    sns.histplot(df[column].dropna(), kde=True)
    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    plt.savefig(f"plots/{column}_histogram.png")
    plt.show()

# Boxplots for numerical features

for column in ["Age", "Fare", "SibSp", "Parch"]:
    plt.figure(figsize=(7, 4))
    sns.boxplot(x=df[column])
    plt.title(f"Boxplot of {column}")
    plt.xlabel(column)
    plt.savefig(f"plots/{column}_boxplot.png")
    plt.show()

# Detect outliers using IQR method

Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (df["Fare"] < lower_limit) |
    (df["Fare"] > upper_limit)
]

print("\nFARE OUTLIER ANALYSIS")
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower limit:", lower_limit)
print("Upper limit:", upper_limit)
print("Number of potential outliers:", len(outliers))

# Correlation matrix

numeric_df = df.select_dtypes(include=["number"])

correlation = numeric_df.corr()

print("\nCORRELATION MATRIX:")
print(correlation)

# Create correlation heatmap
plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap - Titanic Dataset")
plt.tight_layout()

plt.savefig("plots/correlation_heatmap.png")
plt.show()

# Pairplot to study relationships between features

pairplot_data = df[
    ["Survived", "Pclass", "Age", "Fare", "SibSp", "Parch"]
].dropna()

sns.pairplot(
    pairplot_data,
    hue="Survived",
    diag_kind="hist"
)

plt.savefig("plots/pairplot.png")
plt.show()

# Interactive scatter plot using Plotly

fig = px.scatter(
    df,
    x="Age",
    y="Fare",
    color="Survived",
    title="Age vs Fare by Survival",
    labels={
        "Age": "Passenger Age",
        "Fare": "Ticket Fare",
        "Survived": "Survival Status"
    }
)

fig.write_html("plots/age_fare_interactive.html")
fig.show()

# SURVIVAL ANALYSIS

print("\nSURVIVAL ANALYSIS")

# Overall survival count
print("\nSurvival Count:")
print(df["Survived"].value_counts())

# Survival percentage
print("\nSurvival Percentage:")
print(df["Survived"].value_counts(normalize=True) * 100)

# Survival by gender
print("\nSurvival by Gender:")
print(df.groupby("Sex")["Survived"].mean() * 100)

# Survival by passenger class
print("\nSurvival by Passenger Class:")
print(df.groupby("Pclass")["Survived"].mean() * 100)

# Visualize survival by gender
plt.figure(figsize=(7, 5))
sns.barplot(data=df, x="Sex", y="Survived")
plt.title("Survival Rate by Gender")
plt.ylabel("Average Survival (0 to 1)")
plt.savefig("plots/survival_by_gender.png")
plt.show()

# Visualize survival by passenger class
plt.figure(figsize=(7, 5))
sns.barplot(data=df, x="Pclass", y="Survived")
plt.title("Survival Rate by Passenger Class")
plt.ylabel("Average Survival (0 to 1)")
plt.savefig("plots/survival_by_class.png")
plt.show()

# Survival visualization by gender and passenger class

plt.figure(figsize=(7, 5))
sns.barplot(data=df, x="Sex", y="Survived")
plt.title("Survival Rate by Gender")
plt.ylabel("Survival Rate")
plt.savefig("plots/survival_by_gender.png")
plt.show()

plt.figure(figsize=(7, 5))
sns.barplot(data=df, x="Pclass", y="Survived")
plt.title("Survival Rate by Passenger Class")
plt.ylabel("Survival Rate")
plt.savefig("plots/survival_by_class.png")
plt.show()

