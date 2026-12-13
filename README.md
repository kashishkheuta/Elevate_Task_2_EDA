# Exploratory Data Analysis (EDA)

## Elevate Labs Internship – Task 2

### Objective
To perform Exploratory Data Analysis on the Titanic dataset to understand data distributions, patterns, relationships and anomalies using statistical analysis and visualizations.

### Dataset
- Dataset: Titanic
- Total rows: 891
- Total columns: 12

### Tools and Libraries
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Plotly

### Tasks Completed

1. Loaded and explored the Titanic dataset.
2. Generated summary statistics including mean, median, mode and standard deviation.
3. Identified missing values.
4. Created histograms for numerical features.
5. Created boxplots to identify potential outliers.
6. Generated a correlation matrix and heatmap.
7. Created a pairplot to study feature relationships.
8. Created an interactive Plotly scatter plot of Age vs Fare by Survival.
9. Analysed survival patterns by gender and passenger class.
10. Identified patterns, trends and anomalies.

### Key Findings

- The dataset contains 891 passengers and 12 columns.
- Age has 177 missing values.
- Cabin has 687 missing values.
- Embarked has 2 missing values.
- The IQR method identified 116 potential outliers in Fare.
- Overall survival rate was approximately 38.38%.
- Female survival rate was approximately 74.20%.
- Male survival rate was approximately 18.89%.
- First-class survival rate was approximately 62.96%.
- Third-class survival rate was approximately 24.24%.
- Fare and Pclass have a negative correlation of approximately -0.55.

### Project Structure

- `task2.py` – Python source code.
- `titanic.csv` – Original dataset.
- `plots/` – Generated visualizations and interactive Plotly graph.
- `README.md` – Project documentation.

### Conclusion

Exploratory Data Analysis was successfully performed on the Titanic dataset. Statistical analysis and visualizations helped identify missing values, outliers, feature relationships and passenger survival patterns.