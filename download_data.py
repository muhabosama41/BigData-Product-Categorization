from datasets import load_dataset
import os

# Create data folder
os.makedirs("data", exist_ok=True)

# Download dataset
dataset = load_dataset("SurAyush/ProductTitle-To-Category")

# Save training data
dataset["train"].to_parquet("data/train.parquet")

# Save validation data
dataset["validation"].to_parquet("data/validation.parquet")

print("Dataset downloaded successfully!")

print("Training records:", len(dataset["train"]))
print("Validation records:", len(dataset["validation"]))

print(dataset["train"][0])
