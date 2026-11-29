import pandas as pd
import json

# Load datasets
train = pd.read_parquet("data/train.parquet")
validation = pd.read_parquet("data/validation.parquet")

# Basic information
print("Training Shape:", train.shape)
print("Validation Shape:", validation.shape)

print("\nColumns:")
print(train.columns.tolist())

print("\nData Types:")
print(train.dtypes)

print("\nFirst 5 Rows:")
print(train.head())

# Check missing values
print("\nMissing Values:")
print(train.isnull().sum())

# Extract categories
categories = train["target"].apply(json.loads)

for level in ["L0_category", "L1_category",
              "L2_category", "L3_category", "L4_category"]:
    print(f"\n{level} - Unique Categories:",
          categories.apply(lambda x: x[level]).nunique())

# Display category distribution
print("\nTop 10 Main Categories:")
print(categories.apply(lambda x: x["L0_category"]).value_counts().head(10))