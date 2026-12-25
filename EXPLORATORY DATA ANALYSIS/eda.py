import pandas as pd 

# 1. Load the cleaned dataset (keep 'joined' as a real datetime column)
df = pd.read_csv("C:/Desktop/Folders/ML WORKFLOW/DATA CLEANING/cleaned-data.csv", parse_dates=['joined'])

# 2. Ckeck target distribution: how many users are in subscription plan?
print("--- User Count per Plan ---")
print(df['plan'].value_counts())

# 3. Check top cities to see where most users are Located
print("\n--- Top 5 Cities ---")
print(df['city'].value_counts().head(5))

# 4. Compare average age, income, and score across each subscription plan
print("\n--- Average Age, Income, and Score by Plan ---")
print(df.groupby('plan')[['age', 'income', 'score']].mean().round(2))

# 5. Ckeck linear correlations (-1 to +1) between numerical columns
print("\n--- Coreelation Matrix ---")
print(df[['age', 'income', 'score']].corr().round(3))