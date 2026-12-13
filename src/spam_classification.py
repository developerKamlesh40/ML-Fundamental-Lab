import pandas as pd

# Load dataset
df = pd.read_csv("../data/spam.csv")

# Display complete dataset
print(df)

# Display first five rows
print("\nFirst five rows:")
print(df.head())

# Dataset information
print("\nDataset information:")
print(df.info())

# Count spam and not spam
print("\nLabel distribution:")
print(df["label"].value_counts())