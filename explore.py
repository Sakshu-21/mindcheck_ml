import pandas as pd

# Load the data
df = pd.read_csv('mental-heath-in-tech-2016_20161114.csv')

# Basic info
print("Shape:", df.shape)
print("\nNumber of columns:", len(df.columns))
print("\nFirst 5 rows:")
print(df.head())
print("\nMissing values per column:")
print(df.isnull().sum())