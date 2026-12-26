import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# 1. Load engineerd data and split (exact same slpit previous steps)
df = pd.read_csv("C:/Desktop/Folders/ML WORKFLOW/FEATURE ENGINEERING/engineered-data.csv")
X = df.drop(columns=['plan'])
y = df['plan']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 2. Preprocess features (Scale numbers + One-Hot encoder 'city')
num_cols = ['age', 'income', 'score', 'joined_year', 'joined_month', 'tenure_days']
cat_cols = ['city']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ]
)

# 3. Combile preprocessor + RandomForest into one inified pipeline
full_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# 4. Encode target labels
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

# 5. Train the entire pipeline on raw X_train
full_pipeline.fit(X_train, y_train_encoded)

# 6. Evaluate on raw X_test (the pipeline scales & encodes automatically!)
y_pred = full_pipeline.predict(X_test)
print(f"Test Accuracy: {accuracy_score(y_test_encoded, y_pred) * 100:.2f}%")

# 7. Save both trained pipeline and label_encoder to disk
artifact = {
    "pipeline": full_pipeline,
    "label_encoder": label_encoder,
    "max_joined_date": "2025-11-18"  # Saved so FastAPI can calculate tenure_days later
}

joblib.dump(artifact, "model_pipeline.joblib")
print("Success! Saved trained pipeline to 'model_pipeline.joblib'.")