import json

import pandas as pd
import pyarrow.parquet as pq

TRAIN_PATH = "data/train.parquet"
VALIDATION_PATH = "data/validation.parquet"
SAMPLE_GROUPS = 8  # row groups to read for the analysis (about 50k rows each)


def read_sample(path, groups=SAMPLE_GROUPS):
    """Read evenly spaced row groups, so the sample covers every category in the file."""
    pf = pq.ParquetFile(path)
    step = max(1, pf.num_row_groups // groups)
    chosen = list(range(0, pf.num_row_groups, step))[:groups]
    return pf.read_row_groups(chosen).to_pandas()


# Full sizes come from the parquet metadata (no need to load millions of rows)
n_train = pq.ParquetFile(TRAIN_PATH).metadata.num_rows
n_valid = pq.ParquetFile(VALIDATION_PATH).metadata.num_rows
print("Training Rows:", f"{n_train:,}")
print("Validation Rows:", f"{n_valid:,}")
print("TOTAL Rows:", f"{n_train + n_valid:,}")

# Everything below is computed on a spread-out sample, to stay light on memory
train = read_sample(TRAIN_PATH)
print("\nSample used for the analysis:", train.shape)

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
    print(f"\n{level} - Unique Categories (in sample):",
          categories.apply(lambda x: x[level]).nunique())

# Display category distribution
print("\nTop 10 Main Categories (in sample):")
print(categories.apply(lambda x: x["L0_category"]).value_counts().head(10))
