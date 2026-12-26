# Tabular ML Workflow — pandas & scikit-learn

A hands-on walkthrough of the tabular ML pipeline: a small sample customer dataset taken from raw CSV to a trained, serialized Random Forest pipeline, with notes explaining the reasoning behind each step.

The sample dataset (`DATA CLEANING/sample-missing-values.csv`) has 150 rows and 7 columns — `record_id`, `age`, `income`, `city`, `score`, `joined`, `plan` — with 159 missing values across 6 columns.

## What's inside

| Step | Folder | What it does |
| --- | --- | --- |
| 1 | `DATA CLEANING/` | Audits the raw CSV (missing values, duplicates, ranges, unique text), parses dates, imputes numbers with median/mean and text with mode/constant — keeps all 150 rows with 0 missing values → `cleaned-data.csv` |
| 2 | `EXPLORATORY DATA ANALYSIS/` | Plan and city counts, average age/income/score per plan, correlation matrix |
| 3 | `FEATURE ENGINEERING/` | Extracts `joined_year`, `joined_month` and `tenure_days`, drops `record_id` and the raw `joined` column → `engineered-data.csv` |
| 4 | `TRAIN TEST SPLIT/` | Stratified 80/20 split (120 train / 30 test rows, `random_state=42`) preserving the `plan` class balance |
| 5 | `ENCODING AND SCALING/` | Leak-free `ColumnTransformer`: `StandardScaler` on the numeric columns + `OneHotEncoder` on `city`, fit on the training split only; `LabelEncoder` for the `plan` target |
| 6 | `MODEL TRAINING AND EVALUATION/` | Wraps the preprocessing and a `RandomForestClassifier(n_estimators=100, random_state=42)` in one `Pipeline`, fits it on the 120-row training split, prints test accuracy, and saves the fitted pipeline, `LabelEncoder`, and reference date to `model_pipeline.joblib` |

Each folder contains a script (`practice.py`, `eda.py`, `fe.py`, `ttt.py`, `es.py`, `mt.py`), a `notes.md` explaining the code step by step, and the CSV files where relevant.

## The saved model: `model_pipeline.joblib`

`mt.py` exports a dictionary with three keys:

| Key | What it holds | Purpose |
| --- | --- | --- |
| `pipeline` | `Pipeline` with a `ColumnTransformer` preprocessor + `RandomForestClassifier` | Takes raw feature rows (`age`, `income`, `city`, `score`, `joined_year`, `joined_month`, `tenure_days`), applies `StandardScaler` to the 6 numeric columns and `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` to `city`, then predicts an encoded plan |
| `label_encoder` | Fitted `LabelEncoder` | Maps plan names to integers (`enterprise=0`, `free=1`, `pro=2`, `team=3`) and back with `inverse_transform` |
| `max_joined_date` | `"2025-11-18"` | Reference date used to derive `tenure_days` for new users at serving time |

Load it and predict directly on raw features — no manual scaling or encoding is needed:

```python
import joblib
import pandas as pd

artifact = joblib.load("model_pipeline.joblib")

sample = pd.DataFrame([{
    "age": 35,
    "income": 95000.0,
    "city": "Mumbai",
    "score": 65.0,
    "joined_year": 2025,
    "joined_month": 6,
    "tenure_days": 150,
}])

prediction = artifact["pipeline"].predict(sample)
print(artifact["label_encoder"].inverse_transform(prediction)[0])
```

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pandas scikit-learn numpy joblib
```

- `DATA CLEANING/practice.py` reads `sample-missing-values.csv` and writes `cleaned-data.csv` using relative paths, so run it from inside `DATA CLEANING/`.
- `eda.py`, `fe.py`, `ttt.py`, `es.py` and `mt.py` still read their inputs from an absolute local path (`C:/Desktop/Folders/ML WORKFLOW/...`). Update that `pd.read_csv(...)` line to this repository's path before running them.
- `fe.py` writes `engineered-data.csv` and `mt.py` writes `model_pipeline.joblib` to the current working directory. Running `python "MODEL TRAINING AND EVALUATION/mt.py"` from the repo root regenerates the committed `model_pipeline.joblib` in place.

## Notes

- The CSVs and `model_pipeline.joblib` are committed so each stage (and the final artifact) can be inspected without rerunning the earlier scripts.
- The artifact was saved with scikit-learn 1.10.0 and joblib 1.6.0; loading it with incompatible versions may warn or fail.
- This is a small teaching sample with synthetic data: the repository is about the workflow and the reasoning behind each step, not model performance. On the bundled data the Random Forest reaches 100% training accuracy but only ~27% test accuracy, since the features carry almost no signal — the value is the end-to-end, leak-free pipeline structure rather than the predictions.
- `model_pipeline.joblib` is a joblib/pickle file, which can execute code when loaded — only load artifacts you trust.
