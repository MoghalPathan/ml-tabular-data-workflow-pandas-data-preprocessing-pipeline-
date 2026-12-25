# `df.drop(columns=[...])` in Pandas

**`df = df.drop(columns=['record_id', 'joined'])` permanently removes the `record_id` and `joined` columns from your DataFrame.**

---

## Why We Drop These Two Columns

| Column | Why It Was Removed |
| :--- | :--- |
| **`record_id`** | It is just a row counter (`1, 2, 3...`). ID numbers carry zero predictive pattern and can confuse a machine learning model. |
| **`joined`** | ML models cannot read raw calendar dates (`2024-11-18`). Since we already extracted `join_year`, `join_month`, and `tenure_days` from it, the original column is no longer needed. |

---

## Syntax Breakdown
* **`columns=['record_id', 'joined']`** — Tells pandas to look for these names in the column headers (instead of row labels).
* **`df = ...`** — Saves the updated DataFrame back to `df` (the modern, safe replacement for `inplace=True` in pandas 3.0+).



# Feature Engineering Output Explanation: `engineered-data.csv`

We transformed the cleaned dataset into a model-ready structure (`150 rows × 8 columns`) by converting raw calendar dates into numerical features and removing non-predictive columns.

---

## What Changed in the Dataset

| Action | Column(s) | Output Example | Why It Helps Machine Learning |
| :--- | :--- | :--- | :--- |
| **Created** | `joined_year` | `2024`, `2025` | Extracts the signup year as a number so the model can spot year-over-year trends. |
| **Created** | `joined_month` | `11`, `10`, `7`, `6` | Captures seasonal signup patterns (e.g., whether more users upgrade in specific months). |
| **Created** | `tenure_days` | `365`, `391`, `135` | Measures how long a user has been on the platform—longer tenure often correlates with higher subscription tiers. |
| **Dropped** | `record_id` | *(Removed)* | Eliminates arbitrary ID numbers (`1, 2, 3...`) that add random noise. |
| **Dropped** | `joined` | *(Removed)* | Removes the raw date string (`2024-11-18`), which ML algorithms cannot process directly. |

---

## Current Dataset Structure (8 Columns)
* **Numerical Features (5):** `age`, `income`, `score`, `joined_year`, `joined_month`, `tenure_days` *(6 total)*
* **Categorical Features (2):** `city` (nominal text), `plan` (ordinal target: `free` → `pro` → `team` → `enterprise`)

