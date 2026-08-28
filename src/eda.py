import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("../datasets/batch12/train.csv", sep=";")

# Target distribution
print(df["y"].value_counts())

plt.figure(figsize=(6, 4))
sns.countplot(x="y", data=df)
plt.title("Target Distribution")
plt.xlabel("Subscribed")
plt.ylabel("Count")
plt.show()

# Numerical columns
numeric_cols = df.select_dtypes(include="number").columns

print("\nNumerical Columns:")
print(numeric_cols.tolist())

# Correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Categorical columns
categorical_cols = df.select_dtypes(exclude="number").columns

print("\nCategorical Columns:")
print(categorical_cols.tolist())