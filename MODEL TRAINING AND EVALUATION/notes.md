# Saving the Trained ML Pipeline (`joblib` & `Pipeline`)

Instead of saving the `preprocessor` and `RandomForestClassifier` as separate files, we bundled them into a single **`sklearn.pipeline.Pipeline`** and exported everything to **`model_pipeline.joblib`**.

---

## 1. Why Bundle Into a Single `Pipeline`?
* **Zero manual preprocessing in production:** When FastAPI receives new user data later, it can pass raw columns (`age`, `income`, `city`, etc.) straight into `pipeline.predict()`. The pipeline automatically runs `StandardScaler` and `OneHotEncoder` before predicting.
* **Prevents train/serving mismatch:** Guarantees that every live API request goes through the exact same scaling averages and city columns learned during training.

---

## 2. What Was Saved Inside `model_pipeline.joblib`

We packed a Python dictionary (`artifact`) containing three essential pieces so our FastAPI backend has everything it needs in one file:

| Key in `artifact` | What It Stores | Why FastAPI Needs It |
| :--- | :--- | :--- |
| **`"pipeline"`** | The trained `ColumnTransformer` + `RandomForestClassifier` | Automatically scales numbers, encodes `city`, and predicts the plan class (`0, 1, 2, 3`). |
| **`"label_encoder"`** | The fitted `LabelEncoder` | Converts numeric predictions (`0, 1, 2, 3`) back into readable plan names (`'enterprise'`, `'free'`, `'pro'`, `'team'`). |
| **`"max_joined_date"`** | Reference date string (`"2025-11-18"`) | Lets the API calculate `tenure_days` from any new user's `joined` date automatically. |

---

## 3. Code Breakdown

```python
# 1. Combine preprocessing and model into one unified Pipeline
full_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# 2. Train both steps together on raw X_train
full_pipeline.fit(X_train, y_train_encoded)

# 3. Bundle pipeline + encoder + metadata and save to disk
artifact = {
    "pipeline": full_pipeline,
    "label_encoder": label_encoder,
    "max_joined_date": "2025-11-18"
}
joblib.dump(artifact, "model_pipeline.joblib")
```

---

## 4. Verification One-Liner
Run this in your terminal to confirm `model_pipeline.joblib` loads cleanly and predicts on a brand-new sample user:

```powershell
python -c "import joblib, pandas as pd; data = joblib.load('model_pipeline.joblib'); sample = pd.DataFrame([{'age': 35, 'income': 95000.0, 'city': 'Mumbai', 'score': 65.0, 'joined_year': 2025, 'joined_month': 6, 'tenure_days': 150}]); pred = data['pipeline'].predict(sample); print('Predicted Plan:', data['label_encoder'].inverse_transform(pred)[0])"
```
