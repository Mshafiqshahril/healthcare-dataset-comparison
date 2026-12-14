# -*- coding: utf-8 -*-
"""Healthcare Dataset Comparison

Exploratory data analysis and data quality assessment of two public health datasets.
Group project (4 members) for TC3313, Universiti Kebangsaan Malaysia.
Exported from a Google Colab notebook: the text blocks are the notebook's written analysis.
"""

# ==================================================
# PROJECT 1 : EDA AND DATA QUALITY ASSESSMENT
# GROUP NUMBER : GROUP 5
# STEP 1 : DATA LOADING AND DATASET DIMENSIONS
# ==================================================

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display  # built into Colab and Jupyter, needed when run as a script

# Load both datasets
df_diabetes = pd.read_csv("Diabetes Health Indicators.csv")
df_heart = pd.read_csv("heart_attack_prediction_dataset.csv")

# Display dataset dimensions
print("Dataset A - Diabetes Health Indicators")
print("Rows:", df_diabetes.shape[0])
print("Columns:", df_diabetes.shape[1])

print("\nDataset B - Heart Attack Prediction")
print("Rows:", df_heart.shape[0])
print("Columns:", df_heart.shape[1])

"""### STEP 1: Dataset Selection and Relationship

Dataset A, **Diabetes Health Indicators**, contains 433,323 records and 20 variables related to diabetes status, demographics, lifestyle behaviours, and health indicators. Dataset B, **Heart Attack Prediction**, contains 8,763 records and 26 variables related to cardiovascular health and heart attack risk.

Both datasets belong to the healthcare domain and share health-related factors such as BMI, diabetes, smoking, physical activity, and blood pressure. Although they focus on different health conditions, these similarities make them suitable for exploratory analysis and data quality comparison.

**Dataset A Source:** https://www.kaggle.com/datasets/siamaktahmasbi/diabetes-health-indicators

**Dataset B Source:** https://www.kaggle.com/datasets/iamsouravbanerjee/heart-attack-prediction-dataset

# **------------------------- DATASET A ---------------------------------**
"""

# ==================================================
# STEP 2: DATA OVERVIEW - DATASET A
# Diabetes Health Indicators
# ==================================================

# Display the first 5 rows
print("First 5 Rows of Diabetes Health Indicators:")
display(df_diabetes.head())

# Display the last 5 rows
print("\nLast 5 Rows of Diabetes Health Indicators:")
display(df_diabetes.tail())

# ==================================================
# STEP 2.1: DATASET INFORMATION AND DATA TYPES
# Dataset A - Diabetes Health Indicators
# ==================================================

# Display general dataset information
print("Dataset A - Diabetes Health Indicators")
print("\nDataset Information:")
print()
df_diabetes.info()

# Display data types for all columns
print("\nData Types:")
display(df_diabetes.dtypes.to_frame(name="Data Type"))

# Display non-null counts for each column
print("\nNon-Null Values:")
display(df_diabetes.count().to_frame(name="Non-Null Count"))

"""### Interpretation: Dataset Overview and Data Types

Dataset A contains 433,323 records and 20 variables covering demographic information, lifestyle behaviours, and health conditions. The dataset includes both integer and floating-point data types, with several numerical codes representing categorical responses.

The non-null counts also indicate that some variables contain missing values. These characteristics are important for understanding the dataset structure and identifying potential data quality issues before further analysis.
"""

# ==================================================
# STEP 2.2: FEATURE DESCRIPTIONS AND TARGET VARIABLE
# Dataset A - Diabetes Health Indicators
# ==================================================

# Display all feature names and data types
feature_overview = pd.DataFrame({
    "Feature": df_diabetes.columns,
    "Data Type": df_diabetes.dtypes.values,
    "Non-Null Count": df_diabetes.count().values
})

print("Dataset A - Feature Overview:")
print()
display(feature_overview)

# Identify the target variable
target_variable = "DIABETE4"

print("\nTarget Variable:", target_variable)

# Display target categories and frequencies
print("\nTarget Variable Distribution:")
display(
    df_diabetes[target_variable]
    .value_counts(dropna=False)
    .sort_index()
    .to_frame(name="Frequency")
)

"""### Feature Descriptions — Dataset A: Diabetes Health Indicators

| Feature | Description | Data Type / Measurement | Unit |
|---|---|---|---|
| DIABETE4 | Self-reported diabetes status (target variable) | Categorical (coded) | N/A |
| DIABTYPE | Reported type of diabetes | Categorical (coded) | N/A |
| _RFHYPE6 | High blood pressure risk classification | Categorical (coded) | N/A |
| _RFCHOL3 | High cholesterol risk classification | Categorical (coded) | N/A |
| _CHOLCH3 | Cholesterol screening status | Categorical (coded) | N/A |
| _BMI5 | Body Mass Index, stored multiplied by 100 | Numerical | kg/m² after dividing by 100 |
| SMOKE100 | Whether respondent smoked at least 100 cigarettes in lifetime | Categorical (coded) | N/A |
| CVDSTRK3 | History of stroke | Categorical (coded) | N/A |
| _MICHD | History of coronary heart disease or myocardial infarction | Categorical (coded) | N/A |
| EXERANY2 | Physical activity or exercise outside work during the past 30 days | Categorical (coded) | N/A |
| PRIMINS1 | Primary health insurance coverage | Categorical (coded) | N/A |
| MEDCOST1 | Unable to visit doctor due to cost in past 12 months | Categorical (coded) | N/A |
| GENHLTH | Self-rated general health | Ordinal categorical | N/A |
| MENTHLTH | Days mental health was not good in past 30 days | Numerical with special response codes | Days (0–30 after recoding) |
| PHYSHLTH | Days physical health was not good in past 30 days | Numerical with special response codes | Days (0–30 after recoding) |
| DIFFWALK | Difficulty walking or climbing stairs | Categorical (coded) | N/A |
| _SEX | Sex classification | Categorical (coded) | N/A |
| _AGEG5YR | Five-year age group classification | Ordinal categorical | Age group |
| _EDUCAG | Education level classification | Ordinal categorical | N/A |
| _INCOMG1 | Household income group classification | Ordinal categorical | Income group |


Note: Data types describe the variables' analytical meaning, not their pandas storage types. Exact response codes should be checked against the matching BRFSS codebook.

### Interpretation: Target Variable Distribution

The target variable, `DIABETE4`, represents self-reported diabetes status. Most respondents reported no diabetes (82.78%), while 13.80% reported having diabetes. The remaining responses include gestational diabetes, prediabetes, uncertain responses, refusals, and missing values.

This indicates an imbalanced distribution, with the No Diabetes category forming the majority. Such imbalance should be considered in further analysis.
"""

# ==================================================
# STEP 3: DESCRIPTIVE STATISTICS
# Dataset A - Diabetes Health Indicators
# ==================================================

# Create a separate copy for numerical analysis
df_numeric = df_diabetes[["_BMI5", "MENTHLTH", "PHYSHLTH"]].copy()

# Convert BMI to its actual measurement scale
df_numeric["BMI"] = df_numeric["_BMI5"] / 100

# Convert special codes for unhealthy days
for column in ["MENTHLTH", "PHYSHLTH"]:
    df_numeric[column] = df_numeric[column].replace({
        88: 0,
        77: np.nan,
        99: np.nan
    })

    # Retain only valid day counts (0 to 30)
    df_numeric.loc[
        ~df_numeric[column].between(0, 30),
        column
    ] = np.nan

# Select the numerical variables for analysis
numeric_data = df_numeric[["BMI", "MENTHLTH", "PHYSHLTH"]]

# Calculate descriptive statistics
descriptive_stats = numeric_data.describe().T

# Add median and mode
descriptive_stats["median"] = numeric_data.median()
descriptive_stats["mode"] = numeric_data.mode().iloc[0]

# Arrange the statistics
descriptive_stats = descriptive_stats[
    ["count", "mean", "median", "mode",
     "std", "min", "25%", "50%", "75%", "max"]
]

print("Descriptive Statistics - Diabetes Health Indicators")
display(descriptive_stats.round(2))

"""### Interpretation: Descriptive Statistics

The descriptive statistics summarize three numerical health indicators: BMI, poor mental health days (MENTHLTH), and poor physical health days (PHYSHLTH).

BMI has a mean of 28.48, a median of 27.40, and a standard deviation of 6.54. The maximum value of 99.84 suggests a potential extreme value that requires further investigation.

MENTHLTH has a mean of 4.36 days (SD = 8.32), while PHYSHLTH has a mean of 4.48 days (SD = 8.83). Both variables have a median and mode of 0, indicating that at least half of the respondents reported no poor health days in each category.

Overall, the results show variation in BMI and self-reported health conditions, supporting further exploratory analysis.
"""

# ==================================================
# STEP 3.1: CATEGORICAL VARIABLE ANALYSIS
# Dataset A - Diabetes Health Indicators
# ==================================================

# Select categorical variables
categorical_columns = [
    "DIABETE4",
    "_SEX",
    "_AGEG5YR",
    "EXERANY2",
    "SMOKE100"
]

# Calculate frequency and percentage for each variable
for column in categorical_columns:

    print(f"\nCategorical Variable: {column}")

    # Frequency distribution (including missing values)
    frequency = df_diabetes[column].value_counts(
        dropna=False
    ).sort_index()

    # Percentage distribution
    percentage = (
        df_diabetes[column]
        .value_counts(normalize=True, dropna=False)
        .sort_index() * 100
    )

    # Create summary table
    categorical_summary = pd.DataFrame({
        "Frequency": frequency,
        "Percentage (%)": percentage.round(2)
    })

    display(categorical_summary)

"""### Interpretation: Categorical Variable Analysis

The categorical analysis examines diabetes status, sex, age group, physical activity, and smoking history among 433,323 respondents. Most respondents reported no diabetes (82.78%), while 13.80% reported having diabetes.

Female respondents accounted for 52.97%, compared with 47.03% male respondents. Age group code 10 had the highest frequency (10.64%). Regarding lifestyle behaviours, 75.05% reported participating in physical activity, while 58.15% reported having smoked fewer than 100 cigarettes in their lifetime.

Some categorical variables, particularly smoking history, contain missing values or special response codes that should be considered during data quality assessment.
"""

# ==================================================
# STEP 3.2: HISTOGRAM OF BMI DISTRIBUTION
# Dataset A - Diabetes Health Indicators
# ==================================================

# Use BMI values prepared in Step 3.1
bmi_data = numeric_data["BMI"].dropna()

# Create histogram
plt.figure(figsize=(10, 6))

sns.histplot(
    bmi_data,
    bins=40,
    kde=True
)

# Add chart title and labels
plt.title("Distribution of Body Mass Index (BMI)")
plt.xlabel("Body Mass Index (kg/m²)")
plt.ylabel("Frequency")

# Improve chart layout
plt.tight_layout()

# Display chart
plt.show()

"""### Interpretation: BMI Distribution

The histogram shows that most BMI values are concentrated between 20 and 35 kg/m², with the highest frequency around 25–27 kg/m².

The distribution is positively skewed, with a mean BMI of 28.48 exceeding the median of 27.40. This indicates a longer tail towards higher BMI values.

The maximum BMI of 99.84 kg/m² suggests the presence of potential outliers that require further investigation during data quality assessment.
"""

# ==================================================
# STEP 3.3: BAR CHART OF DIABETES STATUS
# Dataset A - Diabetes Health Indicators
# ==================================================

# Define diabetes status categories
diabetes_labels = {
    1: "Diabetes",
    2: "Gestational Diabetes",
    3: "No Diabetes",
    4: "Prediabetes"
}

# Select valid diabetes status categories
diabetes_data = df_diabetes["DIABETE4"]
diabetes_data = diabetes_data[
    diabetes_data.isin(diabetes_labels.keys())
]

# Count respondents in each category
diabetes_counts = diabetes_data.value_counts().sort_index()

# Convert category codes into readable labels
diabetes_counts.index = diabetes_counts.index.map(diabetes_labels)

# Create bar chart
plt.figure(figsize=(10, 6))

ax = sns.barplot(
    x=diabetes_counts.index,
    y=diabetes_counts.values
)

# Add frequency labels above bars
for i, count in enumerate(diabetes_counts.values):
    ax.text(
        i,
        count + 5000,
        f"{count:,}",
        ha="center",
        fontsize=10
    )

# Add chart title and labels
plt.title("Distribution of Diabetes Status")
plt.xlabel("Diabetes Status")
plt.ylabel("Number of Respondents")

# Improve chart layout
plt.ylim(0, diabetes_counts.max() * 1.15)
plt.xticks(rotation=15)
plt.tight_layout()

# Display chart
plt.show()

"""### Interpretation: Diabetes Status Distribution

The bar chart shows that most respondents reported no diabetes (358,706; 82.78%), followed by diabetes (59,786; 13.80%), prediabetes (10,594; 2.44%), and gestational diabetes (3,253; 0.75%).

The distribution is highly imbalanced, with the No Diabetes category representing the majority of respondents. This imbalance should be considered when comparing diabetes-related patterns across categories.

Uncertain responses, refusals, and missing values were excluded from the visualization.
"""

# ==================================================
# STEP 3.4: BOXPLOT OF BMI DISTRIBUTION
# Dataset A - Diabetes Health Indicators
# ==================================================

# Use BMI values prepared in Step 3
bmi_data = numeric_data["BMI"].dropna()

# Create boxplot
plt.figure(figsize=(10, 5))

sns.boxplot(
    x=bmi_data,
    color="skyblue"
)

# Add chart title and labels
plt.title("Boxplot of Body Mass Index (BMI)")
plt.xlabel("Body Mass Index (kg/m²)")

# Improve chart layout
plt.tight_layout()

# Display chart
plt.show()

# Calculate IQR and potential outliers
Q1 = bmi_data.quantile(0.25)
Q3 = bmi_data.quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = bmi_data[
    (bmi_data < lower_bound) |
    (bmi_data > upper_bound)
]

print("BMI Boxplot Statistics")
print(f"Q1: {Q1:.2f}")
print(f"Median: {bmi_data.median():.2f}")
print(f"Q3: {Q3:.2f}")
print(f"IQR: {IQR:.2f}")
print(f"Lower Bound: {lower_bound:.2f}")
print(f"Upper Bound: {upper_bound:.2f}")
print(f"Potential Outliers: {len(outliers):,}")
print(f"Percentage of Potential Outliers: {len(outliers) / len(bmi_data) * 100:.2f}%")

"""### Interpretation: BMI Boxplot

The boxplot shows that the middle 50% of BMI values fall between Q1 (24.10) and Q3 (31.62), with a median of 27.40 and an IQR of 7.52.

Using the 1.5 × IQR method, the lower and upper bounds are 12.82 and 42.90, respectively. A total of 12,966 observations (3.30% of non-missing BMI values) were identified as potential outliers.

The distribution is positively skewed, with several unusually high BMI values. However, these outliers are not necessarily incorrect and should be investigated before making data cleaning decisions.
"""

# ==================================================
# STEP 3.5: BMI VS DIABETES STATUS
# Dataset A - Diabetes Health Indicators
# ==================================================

# Create a separate dataset for comparison
bmi_diabetes = df_diabetes[["DIABETE4", "_BMI5"]].copy()

# Convert BMI to its actual measurement scale
bmi_diabetes["BMI"] = bmi_diabetes["_BMI5"] / 100

# Define diabetes status categories
diabetes_labels = {
    1: "Diabetes",
    2: "Gestational Diabetes",
    3: "No Diabetes",
    4: "Prediabetes"
}

# Keep only the four meaningful diabetes categories
bmi_diabetes = bmi_diabetes[
    bmi_diabetes["DIABETE4"].isin(diabetes_labels.keys())
].copy()

# Convert category codes into readable labels
bmi_diabetes["Diabetes Status"] = (
    bmi_diabetes["DIABETE4"].map(diabetes_labels)
)

# Remove records with missing BMI for this comparison only
bmi_diabetes = bmi_diabetes.dropna(subset=["BMI"])

# Set the order of categories
category_order = [
    "No Diabetes",
    "Prediabetes",
    "Diabetes",
    "Gestational Diabetes"
]

# Create boxplot
plt.figure(figsize=(11, 6))

sns.boxplot(
    data=bmi_diabetes,
    x="Diabetes Status",
    y="BMI",
    order=category_order,
    showfliers=False
)

plt.title("BMI Distribution by Diabetes Status")
plt.xlabel("Diabetes Status")
plt.ylabel("Body Mass Index (kg/m²)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# Calculate BMI statistics for each diabetes category
bmi_summary = (
    bmi_diabetes.groupby("Diabetes Status")["BMI"]
    .agg(["count", "mean", "median", "std"])
    .reindex(category_order)
    .round(2)
)

print("BMI Statistics by Diabetes Status")
display(bmi_summary)

"""### Interpretation: BMI Distribution by Diabetes Status

The boxplot compares BMI values across four diabetes status categories. Respondents with diabetes had the highest mean BMI (31.61), followed by prediabetes (31.13), gestational diabetes (29.27), and no diabetes (27.87).

The median BMI was also higher among respondents with diabetes (30.42) compared with those without diabetes (26.78). Although the distributions overlap, respondents with diabetes or prediabetes generally showed higher BMI values.

These findings suggest an association between BMI and self-reported diabetes status. However, the analysis is descriptive and does not establish a causal relationship.
"""

# ==================================================
# STEP 4: DIABETES STATUS VS PHYSICAL ACTIVITY
# Dataset A - Diabetes Health Indicators
# ==================================================

# Create a separate dataset for comparison
activity_diabetes = df_diabetes[
    ["DIABETE4", "EXERANY2"]
].copy()

# Define category labels
diabetes_labels = {
    1: "Diabetes",
    2: "Gestational Diabetes",
    3: "No Diabetes",
    4: "Prediabetes"
}

activity_labels = {
    1: "Physically Active",
    2: "Not Physically Active"
}

# Keep only valid response categories
activity_diabetes = activity_diabetes[
    activity_diabetes["DIABETE4"].isin(diabetes_labels.keys()) &
    activity_diabetes["EXERANY2"].isin(activity_labels.keys())
].copy()

# Convert codes into readable labels
activity_diabetes["Diabetes Status"] = (
    activity_diabetes["DIABETE4"].map(diabetes_labels)
)

activity_diabetes["Physical Activity"] = (
    activity_diabetes["EXERANY2"].map(activity_labels)
)

# Calculate percentages within each diabetes category
activity_percent = pd.crosstab(
    activity_diabetes["Diabetes Status"],
    activity_diabetes["Physical Activity"],
    normalize="index"
) * 100

# Set category order
category_order = [
    "No Diabetes",
    "Prediabetes",
    "Diabetes",
    "Gestational Diabetes"
]

activity_percent = activity_percent.reindex(category_order)

activity_percent = activity_percent[
    ["Physically Active", "Not Physically Active"]
]

# Display percentage table
print("Physical Activity by Diabetes Status (%)")
display(activity_percent.round(2))

# Create grouped bar chart
ax = activity_percent.plot(
    kind="bar",
    figsize=(11, 6),
    width=0.75
)

plt.title("Physical Activity by Diabetes Status")
plt.xlabel("Diabetes Status")
plt.ylabel("Percentage of Respondents (%)")
plt.xticks(rotation=15)
plt.ylim(0, 100)
plt.legend(title="Physical Activity")

# Add percentage labels above bars
for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.1f%%",
        padding=3,
        fontsize=9
    )

plt.tight_layout()
plt.show()

"""### Interpretation: Physical Activity by Diabetes Status

The grouped bar chart compares physical activity participation across four diabetes status categories. Respondents without diabetes had the highest participation rate (78.04%), followed by gestational diabetes (75.98%), prediabetes (68.71%), and diabetes (59.86%).

Among respondents with diabetes, 40.14% reported no physical activity, compared with 21.96% of respondents without diabetes. This represents an 18.18 percentage-point difference between the two groups.

The findings suggest an association between diabetes status and physical activity participation. However, this descriptive analysis does not establish causation, as other factors may influence these patterns.
"""

# ==================================================
# STEP 5: CORRELATION HEATMAP
# Dataset A - Diabetes Health Indicators
# ==================================================

# Create a separate dataset for correlation analysis
correlation_data = df_diabetes[
    ["_BMI5", "MENTHLTH", "PHYSHLTH", "DIABETE4"]
].copy()

# Convert BMI to actual scale
correlation_data["BMI"] = correlation_data["_BMI5"] / 100

# Handle special response codes for health days
for col in ["MENTHLTH", "PHYSHLTH"]:
    correlation_data[col] = correlation_data[col].replace({
        88: 0,
        77: np.nan,
        99: np.nan
    })

# Create binary diabetes indicator
# 1 = Diabetes, 0 = No Diabetes
# Other categories become NaN
correlation_data["Diabetes"] = (
    correlation_data["DIABETE4"].map({1: 1, 3: 0})
)

# Select variables for correlation
correlation_data = correlation_data[
    ["BMI", "MENTHLTH", "PHYSHLTH", "Diabetes"]
]

# Calculate Pearson correlation matrix
correlation_matrix = correlation_data.corr(method="pearson")

# Display correlation matrix
print("Correlation Matrix - Diabetes Health Indicators")
display(correlation_matrix.round(3))

# Create correlation heatmap
plt.figure(figsize=(9, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    center=0,
    linewidths=0.5
)

plt.title("Correlation Heatmap of Selected Health Indicators")
plt.tight_layout()
plt.show()

"""### Interpretation: Correlation Heatmap

The correlation heatmap examines relationships between BMI, poor mental health days (MENTHLTH), poor physical health days (PHYSHLTH), and diabetes status.

The strongest positive correlation is between MENTHLTH and PHYSHLTH (r = 0.329). BMI shows a weak positive correlation with diabetes (r = 0.202), followed by PHYSHLTH and diabetes (r = 0.161). Meanwhile, MENTHLTH has a negligible correlation with diabetes (r = 0.030).

Overall, the variables show mostly weak positive correlations. Diabetes was represented as a binary variable (1 = Diabetes, 0 = No Diabetes), excluding other diabetes categories from correlations involving diabetes. These relationships do not establish causation.

# **---------------------------- DATASET B ------------------------------**
"""

# ==================================================
# STEP 2: DATA OVERVIEW - DATASET B
# Heart Attack Prediction
# ==================================================

# Display the first 5 rows
print("First 5 Rows of Heart Attack Prediction :")
display(df_heart.head())

# Display the last 5 rows
print("\nLast 5 Rows of Heart Attack Prediction:")
display(df_heart.tail())

# ==================================================
# STEP 2.1: DATASET INFORMATION AND DATA TYPES
# Dataset B - Heart Attack Prediction
# ==================================================

# Display general dataset information
print("Dataset B - Heart Attack Prediction")
print("\nDataset Information:")
print()
df_heart.info()

# Display data types for all columns
print("\nData Types:")
display(df_heart.dtypes.to_frame(name="Data Type"))

# Display non-null counts for each column
print("\nNon-Null Values:")
display(df_heart.count().to_frame(name="Non-Null Count"))

"""### Interpretation: Dataset Overview and Data Types

Dataset B contains 8,763 records and 27 variables covering demographic information, lifestyle behaviours, clinical indicators, and heart health metrics. The dataset includes integer, floating-point, object (string), and categorical data types, with several numerical codes representing binary categorical attributes (e.g., Diabetes, Smoking, Obesity, and Heart Attack Risk).

The non-null counts confirm that all 27 variables contain complete data with no explicit missing values (8,763 non-null entries for every column). These characteristics are essential for understanding the dataset structure, verifying data completeness, and establishing a clean baseline before performing further exploratory data analysis and data quality assessment.
"""

# ==================================================
# STEP 2.2: FEATURE DESCRIPTIONS AND TARGET VARIABLE
# Dataset B - Heart Attack Prediction
# ==================================================

# Display all feature names and data types
feature_overview = pd.DataFrame({
    "Feature": df_heart.columns,
    "Data Type": df_heart.dtypes.values,
    "Non-Null Count": df_heart.count().values
})

print("Dataset B - Feature Overview:")
print()
display(feature_overview)

# Identify the target variable
target_variable = "Heart Attack Risk"

print("\nTarget Variable:", target_variable)

# Display target categories and frequencies
print("\nTarget Variable Distribution:")
print()
display(
    df_heart[target_variable]
    .value_counts(dropna=False)
    .sort_index()
    .to_frame(name="Frequency")
)

"""### Feature Descriptions — Dataset B: Heart Attack Prediction

| Feature | Description | Data Type / Measurement | Unit |
|---|---|---|---|
| Patient ID | Unique identifier for each patient | Categorical (Identifier) | N/A |
| Age | Age of the patient | Numerical (Discrete) | Years |
| Sex | Gender of the patient (Male/Female) | Categorical (Binary) | N/A |
| Cholesterol | Total serum cholesterol level | Numerical (Continuous) | mg/dL |
| Blood Pressure | Systolic and diastolic blood pressure reading (e.g., 120/80) | Categorical (String / Ratio Pair) | mmHg |
| Heart Rate | Resting heart rate | Numerical (Discrete) | bpm |
| Diabetes | Presence of diabetes (0 = No, 1 = Yes) | Categorical (Binary coded) | N/A |
| Family History | Family history of heart disease (0 = No, 1 = Yes) | Categorical (Binary coded) | N/A |
| Smoking | Current smoking status (0 = No, 1 = Yes) | Categorical (Binary coded) | N/A |
| Obesity | Presence of obesity status (0 = No, 1 = Yes) | Categorical (Binary coded) | N/A |
| Alcohol Consumption | Regular alcohol consumption (0 = No, 1 = Yes) | Categorical (Binary coded) | N/A |
| Exercise Hours Per Week | Average hours spent performing physical exercise per week | Numerical (Continuous) | Hours/week |
| Diet | Quality or type of patient diet (Unhealthy, Average, Healthy) | Ordinal categorical | N/A |
| Previous Heart Problems | History of past heart problems (0 = No, 1 = Yes) | Categorical (Binary coded) | N/A |
| Medication Use | Current use of cardiovascular medication (0 = No, 1 = Yes) | Categorical (Binary coded) | N/A |
| Stress Level | Self-reported mental stress rating on a scale from 1 to 10 | Ordinal categorical | Scale (1–10) |
| Sedentary Hours Per Day | Average hours spent being inactive or sitting per day | Numerical (Continuous) | Hours/day |
| Income | Annual household income level | Numerical (Continuous) | USD ($) |
| BMI | Body Mass Index calculated from weight and height | Numerical (Continuous) | kg/m² |
| Triglycerides | Blood triglyceride level | Numerical (Continuous) | mg/dL |
| Physical Activity Days Per Week | Number of days per week engaged in physical activity | Numerical (Discrete) | Days/week |
| Sleep Hours Per Day | Average duration of sleep per day | Numerical (Discrete) | Hours/day |
| Country | Country of patient residence | Categorical (Nominal) | N/A |
| Continent | Geographic continent of origin | Categorical (Nominal) | N/A |
| Hemisphere | Geographic hemisphere (Northern/Southern) | Categorical (Nominal) | N/A |
| Heart Attack Risk | Clinical prediction outcome for heart attack risk (target variable: 0 = No Risk, 1 = High Risk) | Categorical (Binary coded) | N/A |


Note: Data types describe the variables' analytical meaning, not their pandas storage types. Binary indicators (0 and 1) represent categorical health statuses.

### Interpretation: Target Variable Distribution

 Dataset BThe target variable, Heart Attack Risk, represents the clinical prediction status of heart attack risk for each patient. Most respondents are classified as having no significant heart attack risk (64.18%), while 35.82% are classified as being at high risk of a heart attack.   This indicates a moderate class imbalance, with the No Risk category forming the majority. Such imbalance should be taken into consideration during further exploratory data analysis and data quality assessment.
"""

# ==================================================
# STEP 3: DESCRIPTIVE STATISTICS
# Dataset B - Heart Attack Prediction
# ==================================================

# Create a separate copy for numerical analysis (Select key variables only)
df_numeric = df_heart[["Age", "Cholesterol", "Heart Rate", "BMI", "Income"]].copy()

# Select the numerical variables for analysis
numeric_data = df_numeric[["Age", "Cholesterol", "Heart Rate", "BMI", "Income"]]

# Calculate descriptive statistics
descriptive_stats = numeric_data.describe().T

# Add median and mode
descriptive_stats["median"] = numeric_data.median()
descriptive_stats["mode"] = numeric_data.mode().iloc[0]

# Arrange the statistics
descriptive_stats = descriptive_stats[
    ["count", "mean", "median", "mode",
     "std", "min", "25%", "50%", "75%", "max"]
]

print("Descriptive Statistics - Heart Attack Prediction (Selected Variables)")
display(descriptive_stats.round(2))

"""### Interpretation: Descriptive Statistics — Dataset B

The descriptive statistics summarize five key numerical indicators for Dataset B: Age, Cholesterol, Heart Rate, Body Mass Index (BMI), and Annual Income.

* **Age:** Patients have a mean age of 53.71 years (SD = 21.25) with a median of 54.00 years, spanning across a range of 18 to 90 years. The close alignment between the mean and median indicates a fairly balanced age distribution across the sample.
* **Cholesterol:** Serum cholesterol levels show a mean of 259.88 mg/dL (SD = 80.86) and a median of 259.00 mg/dL, ranging from 120.00 mg/dL to 400.00 mg/dL. The average cholesterol level exceeds standard healthy reference thresholds (200 mg/dL), highlighting an elevated overall risk factor within the dataset.
* **Heart Rate:** Resting heart rate averages 75.02 bpm (SD = 20.55) with a median of 75.00 bpm, spanning from 40 to 110 bpm. Both mean and median sit within the normal resting adult range (60–100 bpm).
* **BMI:** Body Mass Index displays a mean of 28.89 kg/m² (SD = 6.32) and a median of 28.77 kg/m², ranging from 18.00 to 40.00 kg/m². This reflects an overall sample population leaning toward the overweight category (BMI ≥ 25).
* **Income:** Household income averages $158,263.18 (SD = $80,575.19) with a median of $157,866.00, ranging from a minimum of $20,062.00 to a maximum of $299,954.00, representing a broad socioeconomic spread.

Overall, the minimal gaps between the mean and median values across all five variables suggest relatively symmetrical distributions without severe extreme skewness, supporting further exploratory data analysis.
"""

# ==================================================
# STEP 3.1: CATEGORICAL VARIABLE ANALYSIS
# Dataset B - Heart Attack Prediction
# ==================================================

# 1. Pilih pemboleh ubah kualitatif/kategori pilihan sahaja
df_categorical = df_heart[[
    "Sex",
    "Diabetes",
    "Smoking",
    "Obesity",
    "Alcohol Consumption",
    "Diet",
    "Heart Attack Risk"
]].copy()

# Select variables for analysis
categorical_columns = [
    "Sex",
    "Diabetes",
    "Smoking",
    "Obesity",
    "Alcohol Consumption",
    "Diet",
    "Heart Attack Risk"
]

# Calculate frequency and percentage for each selected variable
for column in categorical_columns:

    print(f"\nCategorical Variable: {column}")

    # Frequency distribution (including missing values)
    frequency = df_categorical[column].value_counts(dropna=False)

    # Percentage distribution
    percentage = (
        df_categorical[column]
        .value_counts(normalize=True, dropna=False) * 100
    )

    # Create summary table
    categorical_summary = pd.DataFrame({
        "Frequency": frequency,
        "Percentage (%)": percentage.round(2)
    })

    display(categorical_summary)

"""### Interpretation: Categorical Variable Analysis - Dataset B

The categorical variable analysis summarizes seven selected qualitative features for Dataset B, including patient demographic properties, lifestyle habits, clinical conditions, and the heart attack prediction status:

* **Sex:** The dataset exhibits a higher proportion of male patients, comprising **69.74%** (n = 6,111) of the total population, compared to female patients who account for **30.26%** (n = 2,652).
* **Diabetes:** A significant majority of patients in the sample have diabetes (**65.23%**, n = 5,716), while **34.77%** (n = 3,047) do not.
* **Smoking:** The smoking rate is exceptionally high within this dataset, with **89.68%** (n = 7,859) identified as current smokers, compared to only **10.32%** (n = 904) non-smokers.
* **Obesity:** Obesity is almost evenly split across the sample, with **50.14%** (n = 4,394) categorized as obese and **49.86%** (n = 4,369) as non-obese.
* **Alcohol Consumption:** Regular alcohol consumption is reported by **59.81%** (n = 5,241) of patients, while **40.19%** (n = 3,522) do not regularly consume alcohol.
* **Diet:** Dietary patterns are distributed almost uniformly across all three categories: Healthy (**33.78%**, n = 2,960), Average (**33.23%**, n = 2,912$), and Unhealthy (**32.99%**, n = 2,891).
* **Heart Attack Risk:** The target variable shows that **64.18%** (n = 5,624) of patients are classified under the low/no risk group, whereas **35.82%** (n = 3,139) fall under the high heart attack risk group.

Overall, the categorical analysis highlights a high prevalence of risk factors such as smoking, diabetes, and alcohol consumption within the dataset, providing key contextual baseline insights for subsequent exploratory and data quality evaluations.
"""

# ==================================================
# STEP 3.2: HISTOGRAM OF CHOLESTEROL DISTRIBUTION
# Dataset B - Heart Attack Prediction
# ==================================================

# Gunakan nilai Cholesterol dari numeric_data
chol_data = numeric_data["Cholesterol"].dropna()

# Bina histogram
plt.figure(figsize=(10, 6))

sns.histplot(
    chol_data,
    bins=30,
    kde=True
)

# Tambah tajuk dan label paksi
plt.title("Distribution of Cholesterol Levels")
plt.xlabel("Cholesterol (mg/dL)")
plt.ylabel("Frequency")

# Kemaskan susunan carta
plt.tight_layout()

# Paparkan carta
plt.show()

"""### Interpretation: Cholesterol Distribution and Risk Categories — Dataset B

The analysis of serum cholesterol levels in Dataset B is evaluated through both continuous distribution (Step 3.2) and clinical risk categories (Step 3.3):

* **Continuous Distribution (Histogram):** The histogram of cholesterol levels demonstrates a uniform and broad distribution ranging from 120.00 mg/dL to 400.00 mg/dL, with a mean of 259.88 mg/dL and a median of 259.00 mg/dL. The symmetry between the mean and median highlights a balanced spread across the entire measurement range without pronounced skewness.
* **Categorical Distribution (Bar Chart):** When grouped according to standard clinical diagnostic thresholds:
  * **High Cholesterol (≥240 mg/dL):** Forms the absolute majority of the sample population, accounting for **57.67%** (n = 5,054) of patients.
  * **Normal Cholesterol (<200 mg/dL):** Comprises **27.98%** (n = 2,452) of patients.
  * **Borderline High Cholesterol (200–239 mg/dL):** Represents **14.34%** (n = 1,257) of patients.

Overall, more than **72%** of patients in Dataset B exhibit borderline or high cholesterol levels (≥200 mg/dL). This high prevalence of hypercholesterolemia serves as a significant clinical baseline indicator for examining heart attack risk patterns.
"""

# ==================================================
# STEP 3.3: BAR CHART OF CHOLESTEROL CATEGORY
# Dataset B - Heart Attack Prediction
# ==================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Bahagikan kolesterol kepada kategori perubatan
df_heart["Cholesterol_Category"] = pd.cut(
    df_heart["Cholesterol"],
    bins=[0, 199, 239, 1000],
    labels=["Normal (<200)", "Borderline (200-239)", "High (>=240)"]
)

# 2. Hitung jumlah pesakit dalam setiap kategori
chol_counts = df_heart["Cholesterol_Category"].value_counts().sort_index()

# 3. Bina carta bar (bar chart)
plt.figure(figsize=(10, 6))

ax = sns.barplot(
    x=chol_counts.index,
    y=chol_counts.values
)

# 4. Tambah label frekuensi di atas setiap bar
for i, count in enumerate(chol_counts.values):
    ax.text(
        i,
        count + (chol_counts.max() * 0.02),
        f"{count:,}",
        ha="center",
        fontsize=10
    )

# 5. Tambah tajuk dan label paksi
plt.title("Distribution of Cholesterol Category")
plt.xlabel("Cholesterol Category")
plt.ylabel("Number of Patients")

# 6. Kemaskan susunan carta
plt.ylim(0, chol_counts.max() * 1.15)
plt.tight_layout()

# 7. Paparkan carta
plt.show()

"""### Interpretation: Cholesterol Category Distribution — Dataset B

The categorical analysis of serum cholesterol levels classifies patients into three medical risk thresholds based on standard clinical guidelines:

* **High Cholesterol (≥240 mg/dL):** Forms the majority of the sample population, accounting for **57.67%** (n = 5,054) of total patients.
* **Normal Cholesterol (<200 mg/dL):** Comprises **27.98%** (n = 2,452) of patients.
* **Borderline High Cholesterol (200–239 mg/dL):** Represents **14.34%** (n = 1,257) of patients.

Overall, more than **72%** of patients in Dataset B exhibit elevated cholesterol levels (Borderline or High), with hypercholesterolemia (≥240 mg/dL) being the most dominant category. This indicates a high baseline cardiovascular risk within the dataset.
"""

# ==================================================
# STEP 3.4: BOXPLOT OF BMI DISTRIBUTION
# Dataset B - Heart Attack Prediction
# ==================================================

# Use BMI values prepared in Step 3
bmi_data = numeric_data["BMI"].dropna()

# Create boxplot
plt.figure(figsize=(10, 5))

sns.boxplot(
    x=bmi_data,
    color="skyblue"
)

# Add chart title and labels
plt.title("Boxplot of Body Mass Index (BMI)")
plt.xlabel("Body Mass Index (kg/m²)")

# Improve chart layout
plt.tight_layout()

# Display chart
plt.show()

# Calculate IQR and potential outliers
Q1 = bmi_data.quantile(0.25)
Q3 = bmi_data.quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = bmi_data[
    (bmi_data < lower_bound) |
    (bmi_data > upper_bound)
]

print("BMI Boxplot Statistics")
print(f"Q1: {Q1:.2f}")
print(f"Median: {bmi_data.median():.2f}")
print(f"Q3: {Q3:.2f}")
print(f"IQR: {IQR:.2f}")
print(f"Lower Bound: {lower_bound:.2f}")
print(f"Upper Bound: {upper_bound:.2f}")
print(f"Potential Outliers: {len(outliers):,}")
print(f"Percentage of Potential Outliers: {len(outliers) / len(bmi_data) * 100:.2f}%")

"""### Interpretation: Boxplot and Outlier Analysis of BMI — Dataset B

The distribution of Body Mass Index (BMI) for Dataset B is analyzed using the Interquartile Range (IQR) method to assess central tendency, data spread, and potential statistical outliers:

* **Quartiles and Central Tendency:** The median BMI is **28.77 kg/m²**, with the first quartile (Q1) at **23.42 kg/m²** and the third quartile (Q3) at **34.32 kg/m²**. This yields an Interquartile Range (IQR) of **10.90 kg/m²**, indicating that the middle 50% of patients fall between normal weight and Class II obesity thresholds.
* **Outlier Detection:** Based on the standard 1.5 × IQR rule, the calculated lower boundary is **7.07 kg/m²** and the upper boundary is **50.68 kg/m²**.
* **Outlier Assessment:** All recorded BMI values in Dataset B lie strictly within the range of **18.00 kg/m² to 40.00 kg/m²**. Consequently, there are **0 potential outliers identified (0.00%)**.

Overall, the boxplot reflects a symmetrical distribution of BMI across the patient sample without extreme observations, confirming that the BMI feature is well-bounded and free of severe measurement anomalies.
"""

# ==================================================
# STEP 3.5: CHOLESTEROL VS HEART ATTACK RISK
# Dataset B - Heart Attack Prediction
# ==================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Buat salinan dataset dan petakan label Heart Attack Risk (0/1)
chol_risk = df_heart[["Heart Attack Risk", "Cholesterol"]].copy()

risk_labels = {
    0: "Low Risk",
    1: "High Risk"
}

chol_risk["Risk Status"] = chol_risk["Heart Attack Risk"].map(risk_labels)

# 2. Buang rekod yang tiada nilai Cholesterol (jika ada)
chol_risk = chol_risk.dropna(subset=["Cholesterol"])

# 3. Tetapkan urutan kategori
category_order = ["Low Risk", "High Risk"]

# 4. Bina boxplot
plt.figure(figsize=(9, 6))

sns.boxplot(
    data=chol_risk,
    x="Risk Status",
    y="Cholesterol",
    order=category_order,
    showfliers=False
)

plt.title("Cholesterol Distribution by Heart Attack Risk")
plt.xlabel("Heart Attack Risk")
plt.ylabel("Cholesterol (mg/dL)")
plt.tight_layout()
plt.show()

# 5. Kira statistik Cholesterol mengikut Risiko
chol_summary = (
    chol_risk.groupby("Risk Status")["Cholesterol"]
    .agg(["count", "mean", "median", "std"])
    .reindex(category_order)
    .round(2)
)

print("Cholesterol Statistics by Heart Attack Risk")
display(chol_summary)

"""### Interpretation: Cholesterol Distribution by Heart Attack Risk Status — Dataset B

The relationship between serum cholesterol levels and heart attack risk categories (Low Risk vs High Risk) is evaluated to identify potential bi-variate differences:

* **Low Risk Group (0):** Consists of **5,624 patients**, displaying a mean cholesterol level of **258.71 mg/dL** (SD = 80.87) and a median of **258.00 mg/dL**.
* **High Risk Group (1):** Consists of **3,139 patients**, displaying a mean cholesterol level of **261.97 mg/dL** (SD = 80.82) and a median of **261.00 mg/dL**.
* **Comparison & Analysis:** High-risk patients show a slightly higher average cholesterol level compared to low-risk patients (a minor increase of **3.26 mg/dL** in mean value). However, both group distributions exhibit nearly identical standard deviations (~80.8 mg/dL) and overlapping interquartile ranges as illustrated by the boxplots.

Overall, while elevated cholesterol remains a critical health indicator across the dataset, its standalone central tendency between high-risk and low-risk groups shows minimal divergence, suggesting that heart attack risk in this dataset is influenced by a combination of multiple risk factors rather than cholesterol level alone.
"""

# ==================================================
# STEP 4: DIABETES STATUS VS PHYSICAL ACTIVITY
# Dataset B - Heart Attack Prediction
# ==================================================


# 1. Bina dataset berasingan untuk perbandingan
activity_diabetes = df_heart[["Diabetes", "Physical Activity Days Per Week"]].copy()

# 2. Petakan status Diabetes dan kelompokkan Aktiviti Fizikal
diabetes_labels = {
    0: "No Diabetes",
    1: "Diabetes"
}

activity_diabetes["Diabetes Status"] = activity_diabetes["Diabetes"].map(diabetes_labels)

# Pengelompokan: >= 3 hari dianggap Aktif Fizikal, < 3 hari dianggap Tidak Aktif
activity_diabetes["Physical Activity"] = activity_diabetes["Physical Activity Days Per Week"].apply(
    lambda x: "Physically Active" if x >= 3 else "Not Physically Active"
)

# 3. Hitung peratusan di dalam setiap kategori Diabetes
activity_percent = pd.crosstab(
    activity_diabetes["Diabetes Status"],
    activity_diabetes["Physical Activity"],
    normalize="index"
) * 100

# 4. Tetapkan urutan kategori dan kolom
category_order = ["No Diabetes", "Diabetes"]
activity_percent = activity_percent.reindex(category_order)

activity_percent = activity_percent[
    ["Physically Active", "Not Physically Active"]
]

# 5. Paparkan jadual peratusan
print("Physical Activity by Diabetes Status (%)")
display(activity_percent.round(2))

# 6. Bina Carta Bar Berkelompok (Grouped Bar Chart)
ax = activity_percent.plot(
    kind="bar",
    figsize=(11, 6),
    width=0.75
)

plt.title("Physical Activity by Diabetes Status")
plt.xlabel("Diabetes Status")
plt.ylabel("Percentage of Patients (%)")
plt.xticks(rotation=0)
plt.ylim(0, 100)
plt.legend(title="Physical Activity")

# 7. Tambahkan label peratusan di atas setiap bar
for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.1f%%",
        padding=3,
        fontsize=9
    )

plt.tight_layout()
plt.show()

"""### Interpretation: Physical Activity Distribution by Diabetes Status — Dataset B

The bivariate association between self-reported diabetes status and physical activity participation level (categorized as Physically Active for ≥ 3 days/week and Not Physically Active for < 3 days/week) is summarized below:

* **No Diabetes Group:** Among patients without diabetes, **62.36%** are classified as Physically Active (≥ 3 days/week), while **37.64%** are Not Physically Active.
* **Diabetes Group:** Among patients diagnosed with diabetes, **62.42%** are classified as Physically Active, while **37.58%** are Not Physically Active.
* **Comparison & Analysis:** The proportion of physically active individuals is virtually identical across both diabetes groups, showing a negligible difference of only **0.06 percentage points** (62.42% vs 62.36%).

Overall, the cross-tabulation and grouped bar chart demonstrate that physical activity levels are uniformly distributed regardless of diabetes status in Dataset B, indicating no descriptive association between diabetes diagnosis and exercise frequency in this patient cohort.
"""

# ==================================================
# STEP 5: CORRELATION HEATMAP
# Dataset B - Heart Attack Prediction (Selected Data)
# ==================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Pilih HANYA pemboleh ubah numerik penting pilihan sahaja
correlation_cols = [
    "Age",
    "Cholesterol",
    "Heart Rate",
    "BMI",
    "Heart Attack Risk"
]

correlation_data = df_heart[correlation_cols].copy()

# 2. Hitung matriks korelasi Pearson
correlation_matrix = correlation_data.corr(method="pearson")

# 3. Paparkan matriks korelasi
print("Correlation Matrix - Selected Indicators")
display(correlation_matrix.round(3))
print ()

# 4. Bina carta peta haba (heatmap) korelasi
plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    center=0,
    linewidths=0.5
)

plt.title("Correlation Heatmap of Selected Health & Risk Indicators")
plt.tight_layout()
plt.show()

"""### Interpretation: Correlation Heatmap of Selected Health & Risk Indicators — Dataset B

Analisis korelasi Pearson dilakukan untuk menilai hubungan linier antara lima pemboleh ubah numerik utama: Usia (*Age*), Kolesterol (*Cholesterol*), Denyut Jantung (*Heart Rate*), Indeks Jisim Badan (*BMI*), dan Risiko Serangan Jantung (*Heart Attack Risk*):

* **Korelasi dengan Target Variable (Heart Attack Risk):**
  * Nilai korelasi antara *Heart Attack Risk* dengan semua indikator kesihatan berada sangat hampir dengan kosong: *Cholesterol* ($r = 0.02$), *Age* ($r = 0.01$), *Heart Rate* ($r = -0.00$), dan *BMI* ($r = 0.00$).
  * Ini menunjukkan bahawa tiada hubungan linier langsung yang kuat antara mana-mana indikator numerik ini secara individu terhadap risiko serangan jantung dalam dataset ini.

* **Korelasi Antara Pemboleh Ubah Bebas (Multikolineariti):**
  * Korelasi antara pemboleh ubah bebas juga sangat lemah (semua $r < 0.02$), contohnya antara *BMI* dan *Cholesterol* ($r = 0.02$).
  * Ini membuktikan tiada isu multikolineariti (*multicollinearity*) antara pemboleh ubah numerik yang dipilih.

Secara keseluruhannya, matriks korelasi dan peta haba (*heatmap*) menunjukkan bahawa risiko serangan jantung dalam Dataset B tidak boleh diramal hanya berdasarkan satu pemboleh ubah numerik secara terasing. Sebaliknya, penilaian risiko memerlukan analisis gabungan berasaskan pelbagai faktor (*complex non-linear interactions*) dan indikator kategori yang lain.

## **--------------------DATA QUALITY REPORT (ABT & VISUALISATION)---------------------**
"""

#AUTOMATED DATA QUALITY SUMMARY

def get_data_quality_summary(df, name):
    summary = pd.DataFrame({
        'Data Type': df.dtypes,
        'Null Count': df.isnull().sum(),
        'Null Ratio (%)': (df.isnull().sum() / len(df)) * 100,
        'Unique Values': df.nunique()
    })
    print(f"--- Automated Data Health Summary: {name} ---")
    display(summary)

# Summary for both datasets
get_data_quality_summary(df_diabetes, "DATASET A - Diabetes Health Indicators")
print()
get_data_quality_summary(df_heart, "DATASET B - Heart Attack Prediction")

import pandas as pd

# Safely load the dataset if it's not already in memory
try:
    df_temp = df_diabetes
except NameError:
    df_temp = pd.read_csv("Diabetes Health Indicators.csv")

# Identify continuous and categorical features from Dataset A
cardinality_threshold = 15

continuous_features_a = []
categorical_features_a = []

for col in df_temp.columns:
    cardinality = df_temp[col].nunique()
    if cardinality <= cardinality_threshold:
        categorical_features_a.append(col)
    else:
        continuous_features_a.append(col)

print("=== Dataset A: Feature Classification ===")
print(f"Continuous Features ({len(continuous_features_a)}):\n{continuous_features_a}\n")
print(f"Categorical Features ({len(categorical_features_a)}):\n{categorical_features_a}")

import pandas as pd

# Safely load the dataset if it's not already in memory
try:
    df_temp_heart = df_heart
except NameError:
    df_temp_heart = pd.read_csv("heart_attack_prediction_dataset.csv")

# Identify continuous and categorical features from Dataset B
# Using a combined approach: object/string types are categorical,
# and numerical columns are checked against a cardinality threshold (e.g., binary/coded features)
cardinality_threshold = 15

continuous_features_b = []
categorical_features_b = []

for col in df_temp_heart.columns:
    # Skip Patient ID as it is a unique identifier
    if col == 'Patient ID':
        continue

    # Check data type and cardinality
    if df_temp_heart[col].dtype == 'object' or df_temp_heart[col].nunique() <= cardinality_threshold:
        categorical_features_b.append(col)
    else:
        continuous_features_b.append(col)

print("=== Dataset B: Feature Classification ===")
print(f"Continuous Features ({len(continuous_features_b)}):\n{continuous_features_b}\n")
print(f"Categorical Features ({len(categorical_features_b)}):\n{categorical_features_b}")

"""### Data Quality Summaries - Dataset A: Diabetes Health Indicators"""

import pandas as pd
import numpy as np

# Safely load the dataset if it's not already in memory
try:
    df_a = df_diabetes.copy()
except NameError:
    df_diabetes = pd.read_csv("Diabetes Health Indicators.csv")
    df_a = df_diabetes.copy()

# Define the lists based on the earlier cardinality run
continuous_cols = ['_BMI5', 'MENTHLTH', 'PHYSHLTH']
categorical_cols = [
    'DIABETE4', 'DIABTYPE', '_RFHYPE6', '_RFCHOL3', '_CHOLCH3',
    'SMOKE100', 'CVDSTRK3', '_MICHD', 'EXERANY2', 'PRIMINS1',
    'MEDCOST1', 'GENHLTH', 'DIFFWALK', '_SEX', '_AGEG5YR',
    '_EDUCAG', '_INCOMG1'
]

# 1. Continuous Features Summary Table
cont_records = []
for col in continuous_cols:
    series = df_a[col]
    desc = series.describe()
    missing_pct = (series.isnull().sum() / len(df_a)) * 100

    cont_records.append({
        'Feature': col,
        'Count': int(desc['count']) if 'count' in desc else len(series),
        'Miss. (%)': round(missing_pct, 2),
        'Card.': series.nunique(),
        'Min': round(desc['min'], 2) if 'min' in desc else None,
        '1st Qrt.': round(desc['25%'], 2) if '25%' in desc else None,
        'Mean': round(desc['mean'], 2) if 'mean' in desc else None,
        'Median': round(desc['50%'], 2) if '50%' in desc else None,
        '3rd Qrt.': round(desc['75%'], 2) if '75%' in desc else None,
        'Max': round(desc['max'], 2) if 'max' in desc else None,
        'Std.Dev.': round(desc['std'], 2) if 'std' in desc else None
    })

cont_df = pd.DataFrame(cont_records)

# 2. Categorical Features Summary Table
cat_records = []
for col in categorical_cols:
    series = df_a[col]
    total_len = len(df_a)
    count_valid = series.count()  # excludes NaN
    missing_pct = (series.isnull().sum() / total_len) * 100
    cardinality = series.nunique()

    # Value counts sorted by frequency descending
    val_counts = series.value_counts(dropna=True)

    # Mode (1st most frequent)
    if len(val_counts) > 0:
        mode_val = val_counts.index[0]
        mode_freq = val_counts.iloc[0]
        mode_pct = (mode_freq / total_len) * 100
    else:
        mode_val, mode_freq, mode_pct = None, 0, 0.0

    # Second Mode (2nd most frequent)
    if len(val_counts) > 1:
        second_mode_val = val_counts.index[1]
        second_mode_freq = val_counts.iloc[1]
        second_mode_pct = (second_mode_freq / total_len) * 100
    else:
        second_mode_val, second_mode_freq, second_mode_pct = None, 0, 0.0

    cat_records.append({
        'Feature': col,
        'Count': int(count_valid),
        'Miss(%)': round(missing_pct, 2),
        'Card.': cardinality,
        'Mode': mode_val,
        'Mode Freq': int(mode_freq),
        'Mode(%)': round(mode_pct, 2),
        '2nd Mode': second_mode_val,
        '2nd Mode Freq.': int(second_mode_freq),
        '2nd Mode(%)': round(second_mode_pct, 2)
    })

cat_df = pd.DataFrame(cat_records)

print("=== DATASET A: CONTINUOUS FEATURES QUALITY SUMMARY ===")
display(cont_df)
print("\n=== DATASET A: CATEGORICAL FEATURES QUALITY SUMMARY ===")
display(cat_df)

# ==================================================
# STEP 4.0: PREPARATION OF ANALYTICAL BASE TABLE (ABT)
# Dataset A - Diabetes Health Indicators
# ==================================================

# 1. Safely copy the original Dataset A DataFrame to preserve raw data integrity
abt_dataset_a = df_diabetes.copy()

# 2. Define the exact subset of 19 requested features
features_to_keep = [
    '_RFHYPE6', '_RFCHOL3', '_CHOLCH3', 'SMOKE100', 'CVDSTRK3',
    '_MICHD', 'EXERANY2', 'PRIMINS1', 'MEDCOST1', 'GENHLTH',
    'MENTHLTH', 'PHYSHLTH', 'DIFFWALK', '_SEX', '_AGEG5YR',
    '_EDUCAG', '_INCOMG1', '_BMI5', 'DIABETE4'
]

# Filter to retain only the specified columns
abt_dataset_a = abt_dataset_a[features_to_keep]

# 3. Handle BMI Conversion (BRFSS scaling factor rule)
# _BMI5 is stored multiplied by 100 in the raw dataset. We divide by 100
# to restore the physical scale (kg/m²) and store it in a new column 'BMI'.
abt_dataset_a['BMI'] = abt_dataset_a['_BMI5'] / 100

# 4. Display Structural Verification Outputs
print("=== 1. DATASET DIMENSIONS ===")
print(f"Initial raw dataset shape: {df_diabetes.shape}")
print(f"Final prepared ABT shape:  {abt_dataset_a.shape}\n")

print("=== 2. COLUMN DATA TYPES ===")
display(abt_dataset_a.dtypes.to_frame(name="Data Type"))

print("\n=== 3. FIRST 5 ROWS OF THE PREPARED ABT ===")
display(abt_dataset_a.head())

print("\n=== 4. PREPARATION SUMMARY ===")
print("- Prepared 'abt_dataset_a' safely without altering the raw input DataFrame.")
print("- Extracted exact subset of 19 variables preserving individual observation levels (no groupings).")
print("- Target variable 'DIABETE4' remains in its raw state to preserve categorical distributions.")
print("- Physical 'BMI' was created by dividing '_BMI5' by 100, preserving outliers for later quality checks.")
print("- No cleaning, imputation, duplicate removal, or filtering has been performed, leaving data quality intact.")

"""### Data Quality Summaries - Dataset B: Heart Attack Prediction"""

import pandas as pd
import numpy as np

# Safely load Dataset B if not in memory
try:
    df_b = df_heart.copy()
except NameError:
    df_heart = pd.read_csv("heart_attack_prediction_dataset.csv")
    df_b = df_heart.copy()

# Define feature classifications for Dataset B
continuous_cols_b = [
    'Age', 'Cholesterol', 'Heart Rate', 'Exercise Hours Per Week',
    'Sedentary Hours Per Day', 'Income', 'BMI', 'Triglycerides'
]

categorical_cols_b = [
    'Sex', 'Blood Pressure', 'Diabetes', 'Family History', 'Smoking',
    'Obesity', 'Alcohol Consumption', 'Diet', 'Previous Heart Problems',
    'Medication Use', 'Stress Level', 'Physical Activity Days Per Week',
    'Sleep Hours Per Day', 'Country', 'Continent', 'Hemisphere', 'Heart Attack Risk'
]

# 1. Continuous Features Summary Table
cont_records_b = []
for col in continuous_cols_b:
    series = df_b[col]
    desc = series.describe()
    missing_pct = (series.isnull().sum() / len(df_b)) * 100

    cont_records_b.append({
        'Feature': col,
        'Count': int(desc['count']) if 'count' in desc else len(series),
        'Miss. (%)': round(missing_pct, 2),
        'Card.': series.nunique(),
        'Min': round(desc['min'], 2) if 'min' in desc else None,
        '1st Qrt.': round(desc['25%'], 2) if '25%' in desc else None,
        'Mean': round(desc['mean'], 2) if 'mean' in desc else None,
        'Median': round(desc['50%'], 2) if '50%' in desc else None,
        '3rd Qrt.': round(desc['75%'], 2) if '75%' in desc else None,
        'Max': round(desc['max'], 2) if 'max' in desc else None,
        'Std.Dev.': round(desc['std'], 2) if 'std' in desc else None
    })

cont_df_b = pd.DataFrame(cont_records_b)

# 2. Categorical Features Summary Table
cat_records_b = []
for col in categorical_cols_b:
    series = df_b[col]
    total_len = len(df_b)
    count_valid = series.count()
    missing_pct = (series.isnull().sum() / total_len) * 100
    cardinality = series.nunique()

    val_counts = series.value_counts(dropna=True)

    # Mode (1st most frequent)
    if len(val_counts) > 0:
        mode_val = val_counts.index[0]
        mode_freq = val_counts.iloc[0]
        mode_pct = (mode_freq / total_len) * 100
    else:
        mode_val, mode_freq, mode_pct = None, 0, 0.0

    # Second Mode (2nd most frequent)
    if len(val_counts) > 1:
        second_mode_val = val_counts.index[1]
        second_mode_freq = val_counts.iloc[1]
        second_mode_pct = (second_mode_freq / total_len) * 100
    else:
        second_mode_val, second_mode_freq, second_mode_pct = None, 0, 0.0

    cat_records_b.append({
        'Feature': col,
        'Count': int(count_valid),
        'Miss(%)': round(missing_pct, 2),
        'Card.': cardinality,
        'Mode': mode_val,
        'Mode Freq': int(mode_freq),
        'Mode(%)': round(mode_pct, 2),
        '2nd Mode': second_mode_val,
        '2nd Mode Freq.': int(second_mode_freq),
        '2nd Mode(%)': round(second_mode_pct, 2)
    })

cat_df_b = pd.DataFrame(cat_records_b)

print("=== DATASET B: CONTINUOUS FEATURES QUALITY SUMMARY ===")
display(cont_df_b)
print("\n=== DATASET B: CATEGORICAL FEATURES QUALITY SUMMARY ===")
display(cat_df_b)

# ==================================================
# STEP 4.0: PREPARATION OF ANALYTICAL BASE TABLE (ABT)
# Dataset B - Heart Attack Prediction
# ==================================================

# 1. Display the initial raw dataset shape
print("=== 1. INITIAL DATASET SHAPE ===")
print(f"Initial raw Dataset B shape: {df_heart.shape}\n")

# 2. Create the Analytical Base Table by safely copying the original DataFrame
abt_dataset_b = df_heart.copy()

# 3. Display the final prepared ABT shape
print("=== 2. FINAL ABT SHAPE ===")
print(f"Prepared abt_dataset_b shape: {abt_dataset_b.shape}\n")

# 4. Display all ABT column names
print("=== 3. ABT COLUMN NAMES ===")
print(list(abt_dataset_b.columns))
print()

# 5. Display the data types of all columns
print("=== 4. ABT COLUMN DATA TYPES ===")
display(abt_dataset_b.dtypes.to_frame(name="Data Type"))

# 6. Display the first five rows using head()
print("\n=== 5. FIRST 5 ROWS OF THE PREPARED ABT ===")
display(abt_dataset_b.head())

# 7. Summary explanation of ABT preparation
print("\n=== 6. PREPARATION SUMMARY ===")
print("- Copied the original 'df_heart' DataFrame to 'abt_dataset_b' to avoid overwriting original assets.")
print("- Retained all original features, preserving individual observations without groupings or aggregations.")
print("- Kept 'Heart Attack Risk' as the target variable with its original raw values (0 and 1) completely intact.")
print("- Preserved all raw anomalies, missing values, duplicates, and outliers as required for downstream audits.")

"""DATA QUALITY VISUALIZATION : DATASET A"""

import matplotlib.pyplot as plt
import seaborn as sns
import math
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
sns.set_theme(style="whitegrid")

# Copy Dataset A
df_a = df_diabetes.copy()

# --------------------------------------------------
# 1. Define feature groups manually
# --------------------------------------------------

# Categorical features
categorical_cols_a = [
    'DIABETE4',
    'DIABTYPE',
    '_RFHYPE6',
    '_RFCHOL3',
    '_CHOLCH3',
    'SMOKE100',
    'CVDSTRK3',
    '_MICHD',
    'EXERANY2',
    'PRIMINS1',
    'MEDCOST1',
    'GENHLTH',
    'DIFFWALK',
    '_SEX',
    '_AGEG5YR',
    '_EDUCAG',
    '_INCOMG1'
]

# Numerical features
continuous_cols_a = [
    '_BMI5',
    'MENTHLTH',
    'PHYSHLTH'
]

# Keep only columns that exist in the dataset
categorical_cols_a = [
    col for col in categorical_cols_a if col in df_a.columns
]

continuous_cols_a = [
    col for col in continuous_cols_a if col in df_a.columns
]

# --------------------------------------------------
# 2. Visualizing Numerical Features - Dataset A
# --------------------------------------------------

if continuous_cols_a:

    n_cols = 3
    n_rows = math.ceil(len(continuous_cols_a) / n_cols)

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(18, 5 * n_rows)
    )

    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    for i, col in enumerate(continuous_cols_a):

        sns.histplot(
            df_a[col].dropna(),
            kde=True,
            ax=axes[i],
            color='skyblue'
        )

        axes[i].set_title(f'Distribution of {col}')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Frequency')

    # Remove unused subplot spaces
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle(
        'Distribution of Numerical Features - Dataset A',
        fontsize=16,
        y=1.02
    )

    plt.tight_layout()
    plt.show()

# --------------------------------------------------
# 3. Visualizing Categorical Features - Dataset A
# --------------------------------------------------

if categorical_cols_a:

    n_cols = 4
    n_rows = math.ceil(len(categorical_cols_a) / n_cols)

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(20, 5 * n_rows)
    )

    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    for i, col in enumerate(categorical_cols_a):

        plot_data = df_a[col].dropna()

        if plot_data.empty:
            axes[i].set_visible(False)
            continue

        order = sorted(plot_data.unique())

        sns.countplot(
            data=df_a,
            x=col,
            ax=axes[i],
            order=order,
            palette='muted'
        )

        axes[i].set_title(f'Frequency of {col}')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Count')

        if len(order) > 4:
            axes[i].tick_params(axis='x', rotation=45)

    # Remove unused subplot spaces
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle(
        'Distribution of Categorical Features - Dataset A',
        fontsize=16,
        y=1.02
    )

    plt.tight_layout()
    plt.show()

"""DATA QUALITY VISUALIZATION : DATASET B"""

import matplotlib.pyplot as plt
import seaborn as sns
import math
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
sns.set_theme(style="whitegrid")

# Copy Dataset B
df_b = df_heart.copy()

# --------------------------------------------------
# 1. Define feature groups manually
# --------------------------------------------------

# Categorical features
categorical_cols_b = [
    'Sex',
    'Diabetes',
    'Family History',
    'Smoking',
    'Obesity',
    'Alcohol Consumption',
    'Diet',
    'Previous Heart Problems',
    'Medication Use',
    'Country',
    'Continent',
    'Hemisphere',
    'Heart Attack Risk'
]

# Continuous / numerical features
continuous_cols_b = [
    'Age',
    'Cholesterol',
    'Blood Pressure',
    'Heart Rate',
    'Exercise Hours Per Week',
    'Stress Level',
    'Sedentary Hours Per Day',
    'Income',
    'BMI',
    'Triglycerides',
    'Physical Activity Days Per Week',
    'Sleep Hours Per Day'
]

# Exclude Patient ID from visualization
# Patient ID is an identifier, not an analytical feature

# --------------------------------------------------
# 2. Visualizing Continuous Features - Dataset B
# --------------------------------------------------

if continuous_cols_b:

    n_cols = 3
    n_rows = math.ceil(len(continuous_cols_b) / n_cols)

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(18, 5 * n_rows)
    )

    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    for i, col in enumerate(continuous_cols_b):

        sns.histplot(
            df_b[col].dropna(),
            kde=True,
            ax=axes[i],
            color='salmon'
        )

        axes[i].set_title(f'Distribution of {col}')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Frequency')

    # Remove unused subplot spaces
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle(
        'Distribution of Continuous Features - Dataset B',
        fontsize=16,
        y=1.02
    )

    plt.tight_layout()
    plt.show()

# --------------------------------------------------
# 3. Visualizing Categorical Features - Dataset B
# --------------------------------------------------

if categorical_cols_b:

    n_cols = 3
    n_rows = math.ceil(len(categorical_cols_b) / n_cols)

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(18, 5 * n_rows)
    )

    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    for i, col in enumerate(categorical_cols_b):

        plot_data = df_b[col].dropna()

        if plot_data.empty:
            axes[i].set_visible(False)
            continue

        order = sorted(plot_data.unique())

        sns.countplot(
            data=df_b,
            x=col,
            ax=axes[i],
            order=order,
            palette='Set2'
        )

        axes[i].set_title(f'Frequency of {col}')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Count')

        if len(order) > 3:
            axes[i].tick_params(axis='x', rotation=45)

    # Remove unused subplot spaces
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle(
        'Distribution of Categorical Features - Dataset B',
        fontsize=16,
        y=1.02
    )

    plt.tight_layout()
    plt.show()

"""# **--------------------DATA QUALITY ISSUES---------------------**

In this step, we programmatically assess both datasets for core data quality issues:
1. **Missing Values**: Identifying absolute counts and percentages of missing data.
2. **Irregular Cardinality**: Inspecting category distributions to flag unexpected or low-frequency labels.
3. **Outliers**: Pinpointing extreme values using the Interquartile Range (IQR) method on key continuous variables.
"""

# 1. MISSING VALUES ASSESSMENT
import pandas as pd

def analyze_missing_values(df, name):
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / len(df)) * 100
    df_missing = pd.DataFrame({
        'Missing Count': missing_count,
        'Percentage (%)': missing_pct.round(2)
    })
    print(f"=== Missing Values in {name} ===")
    # Display the complete table of missing values for transparency
    display(df_missing.sort_values(by='Missing Count', ascending=False))
    print()

analyze_missing_values(df_diabetes, "Dataset A - Diabetes Health Indicators")
analyze_missing_values(df_heart, "Dataset B - Heart Attack Prediction")

def analyze_cardinality(df, name):
    print(f"=== Cardinality Analysis: {name} ===")

    df_card = pd.DataFrame({
        'Feature': df.columns,
        'Cardinality': [df[col].nunique() for col in df.columns]
    })

    display(df_card)
    print()

analyze_cardinality(df_diabetes, "Dataset A - Diabetes Health Indicators")
analyze_cardinality(df_heart, "Dataset B - Heart Attack Prediction")

# 3. OUTLIER DETECTION USING IQR

import pandas as pd

def assess_outliers_iqr(df, columns, name, special_codes=None):
    print(f"=== Outlier Detection via IQR: {name} ===")

    outlier_summary = []

    for col in columns:
        if col not in df.columns:
            continue

        series = pd.to_numeric(df[col], errors='coerce')

        # Exclude special codes if specified
        if special_codes and col in special_codes:
            series = series.replace(special_codes[col], float('nan'))

        series = series.dropna()

        if series.empty:
            continue

        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outlier_count = (
            (series < lower_bound) | (series > upper_bound)
        ).sum()

        outlier_pct = (outlier_count / len(series)) * 100

        outlier_summary.append({
            'Feature': col,
            'Q1': round(Q1, 2),
            'Q3': round(Q3, 2),
            'IQR': round(IQR, 2),
            'Lower Bound': round(lower_bound, 2),
            'Upper Bound': round(upper_bound, 2),
            'Outlier Count': outlier_count,
            'Outlier Percentage (%)': round(outlier_pct, 2)
        })

    df_outlier = pd.DataFrame(outlier_summary)

    if not df_outlier.empty:
        display(df_outlier)
    else:
        print("No numerical features available.")

    print()


# Dataset A: Diabetes Health Indicators
assess_outliers_iqr(
    df_diabetes,
    ['_BMI5', 'MENTHLTH', 'PHYSHLTH'],
    "Dataset A - Diabetes Health Indicators",
    special_codes={
        'MENTHLTH': [77, 88, 99],
        'PHYSHLTH': [77, 88, 99]
    }
)


# Dataset B: Heart Attack Prediction
assess_outliers_iqr(
    df_heart,
    [
        'Age',
        'Cholesterol',
        'Heart Rate',
        'BMI',
        'Income',
        'Triglycerides'
    ],
    "Dataset B - Heart Attack Prediction"
)

"""# **--------------------DATA QUALITY ASSESSMENT---------------------**"""

# ==================================================
# COMPARISON TABLE AND CHART: DATA QUALITY
# ==================================================

# BMI outliers using the 1.5 x IQR rule
# Dataset A stores BMI x 100, so divide by 100 first
bmi_a = df_diabetes['_BMI5'].dropna() / 100
q1a, q3a = bmi_a.quantile([0.25, 0.75])
iqra = q3a - q1a
outliers_a = int(((bmi_a < q1a - 1.5 * iqra) | (bmi_a > q3a + 1.5 * iqra)).sum())

bmi_b = df_heart['BMI'].dropna()
q1b, q3b = bmi_b.quantile([0.25, 0.75])
iqrb = q3b - q1b
outliers_b = int(((bmi_b < q1b - 1.5 * iqrb) | (bmi_b > q3b + 1.5 * iqrb)).sum())

# Comparison table
comparison = pd.DataFrame({
    'Quality Metric': ['Total records', 'Number of features',
                       'Missing values (% of all cells)',
                       'BMI outliers (1.5 x IQR)',
                       'Unique values in BMI-related column'],
    'Dataset A: Diabetes': [
        f"{df_diabetes.shape[0]:,}",
        df_diabetes.shape[1],
        f"{df_diabetes.isnull().sum().sum() / df_diabetes.size * 100:.2f}%",
        f"{outliers_a:,} ({outliers_a / len(bmi_a) * 100:.2f}%)",
        f"{df_diabetes['_BMI5'].nunique():,} (_BMI5)"],
    'Dataset B: Heart Attack': [
        f"{df_heart.shape[0]:,}",
        df_heart.shape[1],
        f"{df_heart.isnull().sum().sum() / df_heart.size * 100:.2f}%",
        f"{outliers_b:,} ({outliers_b / len(bmi_b) * 100:.2f}%)",
        f"{df_heart['BMI'].nunique():,} (BMI)"],
})
display(comparison)

# Chart: missing values per feature (Dataset A) and BMI outlier counts
missing_a = df_diabetes.isnull().mean().mul(100).sort_values(ascending=False)
missing_a = missing_a[missing_a > 0]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

missing_a.plot(kind='bar', ax=axes[0], color='steelblue')
axes[0].set_title('Dataset A: Missing values by feature (%)')
axes[0].set_ylabel('% missing')
axes[0].tick_params(axis='x', rotation=45)

axes[1].bar(['Dataset A', 'Dataset B'], [outliers_a, outliers_b],
            color=['steelblue', 'gray'])
axes[1].set_title('BMI outliers (1.5 x IQR rule)')
axes[1].set_ylabel('Count')
for i, v in enumerate([outliers_a, outliers_b]):
    axes[1].text(i, v, f"{v:,}", ha='center', va='bottom')

plt.tight_layout()
plt.show()

"""### Conclusion: Which Dataset Has Better Quality

Dataset B has better overall data quality for this EDA. It has no missing values and no BMI outliers, so it is complete and consistent enough to analyze with little preparation. Its usefulness is limited mainly by its size (8,763 records) and by the weak correlations between its numerical features and heart attack risk.

Dataset A is much larger (433,323 records) and therefore more useful for modeling, but it needs more work before analysis. DIABTYPE is 94.40% missing and cannot be used as a reliable input. The BMI values are stored multiplied by 100, and 12,966 values (3.30%) fall outside the 1.5 × IQR range, with a maximum of 99.84 kg/m² that is likely a recording error.

Overall, we would use Dataset B for a quick and clean analysis, and Dataset A for a larger study once the missing values and BMI scaling have been handled.
"""