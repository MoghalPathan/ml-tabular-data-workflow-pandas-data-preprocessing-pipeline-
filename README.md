# Tabular ML Workflow — pandas & scikit-learn

A hands-on walkthrough of the tabular data preparation pipeline: a small sample customer dataset taken from raw CSV to a stratified train/test split, with notes explaining the reasoning behind each step.

The sample dataset (`DATA CLEANING/sample-missing-values.csv`) has 150 rows and 7 columns — `record_id`, `age`, `income`, `city`, `score`, `joined`, `plan` — with 159 missing values across 6 columns.

## What's inside

| Step | Folder | What it does |
| --- | --- | --- |
| 1 | `DATA CLEANING/` | Audits the raw CSV (missing values, duplicates, ranges, unique text), parses dates, imputes numbers with median/mean and text with mode/constant — keeps all 150 rows with 0 missing values → `cleaned-data.csv` |
| 2 | `EXPLORATORY DATA ANALYSIS/` | Plan and city counts, average age/income/score per plan, correlation matrix |
| 3 | `FEATURE ENGINEERING/` | Extracts `joined_year`, `joined_month` and `tenure_days`, drops `record_id` and the raw `joined` column → `engineered-data.csv` |
| 4 | `TRAIN TEST SPLIT/` | Stratified 80/20 split (120 train / 30 test rows, `random_state=42`) preserving the `plan` class balance |
| 5 | `ENCODING AND SCALING/` | Leak-free `ColumnTransformer`: `StandardScaler` on the numeric columns + `OneHotEncoder` on `city`, fit on the training split only; `LabelEncoder` for the `plan` target |

Each folder contains a script (`practice.py`, `eda.py`, `fe.py`, `ttt.py`, `es.py`), a `notes.md` explaining the code step by step, and the CSV files where relevant.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pandas scikit-learn numpy
```

- `DATA CLEANING/practice.py` reads `sample-missing-values.csv` from its own folder and writes `cleaned-data.csv` there.
- `eda.py`, `fe.py`, `ttt.py` and `es.py` still read from an absolute local path (`C:/Desktop/Folders/ML WORKFLOW/...`). Update that `pd.read_csv(...)` line to this repository's path before running them.

## Notes

- The CSVs are committed so each stage can be inspected without rerunning the earlier ones.
- This is a small teaching sample: the repository is about the workflow and the reasoning behind each step, not model performance.
