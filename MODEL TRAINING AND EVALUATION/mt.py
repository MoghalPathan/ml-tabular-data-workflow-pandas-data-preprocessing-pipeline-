import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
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

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# 3. Encode target labels ('enterprise': 0, 'free':1, 'pro': 2, 'team': 3)
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

# 4. Initialize and train the Random Forest model (Step 6: Model Training)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_processed, y_train_encoded)

# 5. Predict on the unseen test set (Step 7: Model Evaluation)
y_pred = model.predict(X_test_processed)

# 6. Print evaluation metrics and sample predictions
print("--- Model Evaluation ---")
print(f"Test Accuracy: {accuracy_score(y_test_encoded, y_pred) * 100:.2f}%\n")

print("--- Classificatio Report ---")
print(classification_report(y_test_encoded, y_pred, target_names=label_encoder.classes_, zero_division=0))

# Convert first 5 numeric predictions back into readable plan names
predicted_plans = label_encoder.inverse_transform(y_pred[:5])
actual_plans = y_test.iloc[:5].values
print("First 5 Predicted PLans:", predicted_plans)
print("First 5 Actual Plans:   ", actual_plans)