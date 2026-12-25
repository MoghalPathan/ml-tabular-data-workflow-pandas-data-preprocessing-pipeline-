import pandas as pd

# 1. Load the cleaned dataset
df = pd.read_csv("C:/Desktop/Folders/ML WORKFLOW/DATA CLEANING/cleaned-data.csv", parse_dates=['joined'])

# 2. Extract useful date features from 'joined'
df['joined_year'] = df['joined'].dt.year
df['joined_month'] = df['joined'].dt.month
df['tenure_days'] = (df['joined'].max() - df['joined']).dt.days

# 3. Drop 'record_id' (adds noise) and original 'joined' (replaced by number above)
df = df.drop(columns=['record_id', 'joined'])

# 4. inspect the newly engineered features
print("--- Engineered Dataset (First 5 Rows) ---")
print(df.head())

print("\n Updated Columns ---")
print(df.columns.tolist())

# 5. Save the engineered dataset for the next ML steps
df.to_csv("engineered-data.csv", index=False)
print("\nSuccess! Saved to 'engineered-data.csv'.")