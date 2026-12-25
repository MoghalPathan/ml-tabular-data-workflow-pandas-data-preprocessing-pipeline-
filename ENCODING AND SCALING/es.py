import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder

# 1. Load engineered data and spli (exact same split as step 4)
df = pd.read_csv("C:/Desktop/Folders/ML WORKFLOW/FEATURE ENGINEERING/engineered-data.csv")
X = df.drop(columns=['plan'])
y = df['plan']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 2. Define which columns are numbers vs. text categories
num_cols = ['age', 'income', 'score', 'joined_year', 'joined_month', 'tenure_days']
cat_cols = ['city']

# 3. Build a preprocessor: scale numbers + One-Hot encode 'city'
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols), 
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ]
)

# 4. Fir ONLY on X_train, then transform both X_train and X_test
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# 5. Encode target labels('free', 'pro', 'team', 'enterprise' -> 0, 1, 2, 3)
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

# 6. Verify the final numerical shapes
print("--- Processed Shapes ---")
print(f"X_train_processed: {X_train_processed.shape}")
print(f"X_test_processed:  {X_test_processed.shape}")
print("\nTarget mapping:", dict(zip(label_encoder.classes_, range(len(label_encoder.classes_)))))
print("Sample scaled & encoded row (first 8 values):\n", X_train_processed[0][8].round(2))