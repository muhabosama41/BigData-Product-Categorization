import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, from_json, regexp_extract, trim
)
from pyspark.sql.types import StructType, StructField, StringType

# Start Spark
spark = SparkSession.builder \
    .appName("ProductCategorization_Preprocessing") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print(
    "Hadoop Version:",
    spark.sparkContext._jvm.org.apache.hadoop.util.VersionInfo.getVersion()
)
# Load data
df = spark.read.parquet("data/train.parquet")


# Define JSON schema
target_schema = StructType([
    StructField("details_Brand", StringType(), True),
    StructField("L0_category", StringType(), True),
    StructField("L1_category", StringType(), True),
    StructField("L2_category", StringType(), True),
    StructField("L3_category", StringType(), True),
    StructField("L4_category", StringType(), True)
])

# Parse target JSON
df = df.withColumn(
    "parsed_target",
    from_json(col("target"), target_schema)
)

# Extract product information
df = df.withColumn(
    "product_title",
    trim(regexp_extract(col("input"), r"Title: (.*)", 1))
)

df = df.withColumn(
    "store",
    trim(regexp_extract(col("input"), r"Store: (.*)", 1))
)

df = df.withColumn(
    "manufacturer",
    trim(regexp_extract(col("input"), r"Manufacturer: (.*)", 1))
)

# Extract categories
df = df.withColumn(
    "brand", col("parsed_target.details_Brand")
)

for level in ["L0", "L1", "L2", "L3", "L4"]:
    df = df.withColumn(
        f"{level}_category",
        col(f"parsed_target.{level}_category")
    )

# Select final columns
clean_df = df.select(
    "product_title",
    "store",
    "manufacturer",
    "brand",
    "L0_category",
    "L1_category",
    "L2_category",
    "L3_category",
    "L4_category"
)

# Display results
print("Cleaned Data Schema:")
clean_df.printSchema()

print("Sample Cleaned Records:")
clean_df.show(5, truncate=False)

print("Total Records:", clean_df.count())

# Check missing values
print("Missing Values:")
for column in clean_df.columns:
    missing = clean_df.filter(
        col(column).isNull() | (trim(col(column)) == "")
    ).count()

    print(column, ":", missing)

# Save processed data
# Save processed data using Pandas and PyArrow
import os
import os

output_path = os.path.abspath("processed_data_test.parquet")
processed_pdf = clean_df.toPandas()
processed_pdf.to_parquet(
    output_path,
    index=False,
    engine="pyarrow"
)

print("Saved successfully:", output_path)
print("Rows:", len(processed_pdf))

print("Preprocessing completed successfully!")

spark.stop()