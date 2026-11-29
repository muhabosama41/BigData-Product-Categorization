import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession

# Create Spark Session
spark = SparkSession.builder \
    .appName("ProductCategorization") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Load Training Data
train_df = spark.read.parquet("data/train.parquet")

# Load Validation Data
validation_df = spark.read.parquet("data/validation.parquet")

# Display basic information
print("Training Data")
print("Rows:", train_df.count())
print("Columns:", train_df.columns)

print("\nValidation Data")
print("Rows:", validation_df.count())

# Display Schema
print("\nData Schema:")
train_df.printSchema()

# Display Sample Records
print("\nSample Records:")
train_df.show(5, truncate=False)

spark.stop()
