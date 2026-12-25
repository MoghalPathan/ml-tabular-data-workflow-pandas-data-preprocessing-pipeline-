import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load the engineered dataset
df = pd.read_csv("C:/Desktop/Folders/ML WORKFLOW/FEATURE ENGINEERING/engineered-data.csv")

# 2. Separate inputes (X) and target (y = what we want to predict)
X = df.drop(columns=['plan'])
y = df['plan']

# 3. Split into 80% Training (120 rows) and 20% Testing (30 rows)
# stractify=y keeps the exact same plan percentages in both train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Verify the split shapes and class balance
print("--- Split Shapes ---")
print(f"X_train: {X_train.shape} | y_train: {y_train.shape}")
print(f"X_test: {X_test.shape} | y_test: {y_test.shape}")

print("\n--- Plan Distribution in y_train vs y_test ---")
print("Train:\n", y_train.value_counts(normalize=True).round(2))
print("\nTest:\n", y_test.value_counts(normalize=True).round(2))