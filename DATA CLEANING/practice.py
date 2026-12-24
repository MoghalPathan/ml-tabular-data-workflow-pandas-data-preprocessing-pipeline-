import numpy as np 
import pandas as pd

df = pd.read_csv("sample-missing-values.csv")


print("Original Data...")
print(df)

print()
print("prints information about a DataFrame including the index dtype and columns, non-NA values and memory usage")
print(df.info())

print()
print("First 5 rows.")
print(df.head())

print()
print("last 5  rows.")
print(df.tail())

print()
print(f"size of Dataset: {df.shape}")

print()
print("Name of columns")
print(df.columns.tolist())

print()
print("Number of missing values in each column")
print(df.isnull().sum())

# Check if there are any exact duplicate rows in the dataset
print()
print(f"Checking exact duplicates in each row: {df.duplicated().sum()}")

# Check min, max, mean, and median of numerical columns to spot weird values
print()
print("\nSummary statistics:")
print(df.describe())

# Check unique values in 'city' and 'plan' to spot typos or extra spaces
print("\nUnieue Cities:", df['city'].unique())
print("\nUnique Plans:", df['plan'].unique())

#Convert 'joined' to real datetime and fill missing text columns
df['joined'] = pd.to_datetime(df['joined'])
df['city'] = df['city'].fillna("Unknown")
df['plan'] = df['plan'].fillna(df["plan"].mode()[0])

#Fill missing numeric columns and median join date
df['age'] = df['age'].fillna(df['age'].median()).astype('int64')
df['income'] = df['income'].fillna(df['income'].median())
df['score'] = df['score'].fillna(df['score'].mean())
df['joined'] = df['joined'].fillna(df['joined'].median())

#Final check and export to a new CSV file
print("\nMissing values after cleaning:")
print(df.isnull().sum())
print(df.info())

df.to_csv("cleaned-data.csv", index=False)
print("\nSuccess! Cleaned data saved to 'cleaned-data.csv'.")