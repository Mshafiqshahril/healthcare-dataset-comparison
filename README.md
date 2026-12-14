# Healthcare Dataset Comparison

Exploratory data analysis (EDA) and data quality assessment of two public health datasets, to decide which one is better suited for analysis.

This was a group project by four students for TC3313 at Universiti Kebangsaan Malaysia (UKM).

## Datasets

| | Dataset A | Dataset B |
|---|---|---|
| Name | [Diabetes Health Indicators](https://www.kaggle.com/datasets/siamaktahmasbi/diabetes-health-indicators) | [Heart Attack Prediction](https://www.kaggle.com/datasets/iamsouravbanerjee/heart-attack-prediction-dataset) |
| Records | 433,323 | 8,763 |
| Variables | 20 | 26 |
| Target | `DIABETE4` | `Heart Attack Risk` |

The CSV files are not included in this repository. Download them from the links above.

## What the analysis covers

1. Data overview, data types and feature descriptions
2. Descriptive statistics and categorical distributions
3. Charts: histograms, bar charts, boxplots and correlation heatmaps
4. Analytical Base Table (ABT) preparation
5. Data quality checks: missing values, cardinality and outliers (1.5 x IQR rule)
6. Side-by-side quality comparison and conclusion

## My contribution

I (Shafiq Shahril) worked on part 6, the data quality comparison and conclusion:

- A table comparing both datasets on records, features, missing values, BMI outliers and unique BMI values
- Charts of missing values by feature in Dataset A and BMI outliers in both datasets
- The conclusion on which dataset has better quality, and what each one is suited for

The code is in the "Data Quality Assessment" section at the end of `healthcare_dataset_comparison.py`. The other parts were done by my group members.

## Main findings

**Data quality**

| | Dataset A | Dataset B |
|---|---|---|
| Missing values | Yes, `DIABTYPE` is 94.40% missing | None |
| BMI outliers | 12,966 (3.30%) | 0 |
| Preparation needed | Recode special responses, rescale BMI | Little |

**Health patterns**

- In Dataset A, people with diabetes had a higher mean BMI (31.61) than people without it (27.87).
- In Dataset A, 59.86% of people with diabetes were physically active, compared with 78.04% of people without it.
- In Dataset B, the numerical features checked had almost no linear correlation with heart attack risk.

These results are descriptive and do not show cause and effect.

**Conclusion:** Dataset B suits a quick, clean analysis. Dataset A suits a larger study once its missing values and BMI scaling are handled.

## How to run

1. Install the libraries:

   ```bash
   pip install -r requirements.txt
   ```

2. Download both datasets and put the CSV files in this folder with these exact names:
   - `Diabetes Health Indicators.csv`
   - `heart_attack_prediction_dataset.csv`

3. Run the script:

   ```bash
   python healthcare_dataset_comparison.py
   ```

Charts open one at a time: close a chart to continue. The code was written in Google Colab, so it can also be pasted into a notebook there.

## Built with

Python, pandas, NumPy, Matplotlib and Seaborn
