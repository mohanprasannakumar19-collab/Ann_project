import pandas as pd

df = pd.read_csv("../datasets/batch12/train.csv", sep=";")

print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicates:", df.duplicated().sum())

print("\nTarget distribution:")
print(df["y"].value_counts())

print("\nFirst 5 rows:")
print(df.head())