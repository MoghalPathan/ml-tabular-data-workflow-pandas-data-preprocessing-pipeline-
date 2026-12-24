# Data Cleaning Pipeline: `sample-missing-values.csv`

## Overview
We performed **end-to-end data cleaning and preprocessing** on a 150-row raw dataset containing **159 missing values** across 6 columns. Instead of dropping rows with `dropna()`—which would have wiped out most of the dataset—we preserved **100% of the records (150 rows)** by auditing data distributions, fixing data types, and applying statistical imputation.

---

## Horizontal Data Cleaning Workflow

```mermaid
flowchart LR
    A["1. Load Raw CSV<br/>(150 rows, 7 cols)<br/>159 missing values"] --> B["2. Audit & Inspect<br/>0 duplicates found<br/>Checked min/max & unique text"]
    B --> C["3. Fix Dates & Text<br/>joined → datetime64<br/>city → 'Unknown'<br/>plan → mode()"]
    C --> D["4. Impute Numbers & Dates<br/>age → median & int64<br/>income & joined → median<br/>score → mean"]
    D --> E["5. Verify & Export<br/>0 missing values left<br/>Saved cleaned-data.csv"]
```

---

## Step-by-Step Breakdown of What We Did

| Step | Operation | Columns Affected | Why We Did It |
| :--- | :--- | :--- | :--- |
| **1. Inspection** | `shape`, `info()`, `isnull().sum()` | All 7 columns | Identified 159 scattered `NaN` values and saw that `joined` was stored as text (`str`) and `age` as decimal (`float64`). |
| **2. Audit** | `duplicated().sum()`, `describe()`, `unique()` | `age`, `income`, `score`, `city`, `plan` | Confirmed 0 duplicate rows, no spelling typos in categories, and no extreme outliers skewing the averages. |
| **3. Date & Text Cleaning** | `pd.to_datetime()`, `.fillna()` | `joined`, `city`, `plan` | Converted text dates into real `datetime64` objects; labeled missing cities as `"Unknown"` to avoid location bias; filled missing plans with the most common tier (`mode()`). |
| **4. Numeric Imputation** | `.median()`, `.mean()`, `.astype('int64')` | `age`, `income`, `score`, `joined` | Filled missing `income`, `age`, and `joined` with their middle values (`median`), filled `score` with its average (`mean`), and converted `age` to clean whole numbers (`int64`). |
| **5. Verification & Export** | `isnull().sum()`, `to_csv(..., index=False)` | All 7 columns | Verified 0 missing values remained across all 150 rows and exported a clean backup file (`cleaned-data.csv`). |

---

## Complete Clean Python Script

```python
import pandas as pd

# 1. Load the raw dataset
df = pd.read_csv("sample-missing-values.csv")

# 2. Audit duplicates, summary stats, and unique categories
print("Duplicate rows:", df.duplicated().sum())
print(df.describe())
print("Unique cities:", df['city'].unique())
print("Unique plans:", df['plan'].unique())

# 3. Convert 'joined' to real datetime and fill missing text columns
df['joined'] = pd.to_datetime(df['joined'])
df['city'] = df['city'].fillna("Unknown")
df['plan'] = df['plan'].fillna(df['plan'].mode()[0])

# 4. Fill missing numeric columns and median join date
df['age'] = df['age'].fillna(df['age'].median()).astype('int64')
df['income'] = df['income'].fillna(df['income'].median())
df['score'] = df['score'].fillna(df['score'].mean())
df['joined'] = df['joined'].fillna(df['joined'].median())

# 5. Final check and export to a new CSV file
print("\nMissing values after cleaning:")
print(df.isnull().sum())
print(df.info())

df.to_csv("cleaned-data.csv", index=False)
print("\nSuccess! Cleaned data saved to 'cleaned-data.csv'.")
```
