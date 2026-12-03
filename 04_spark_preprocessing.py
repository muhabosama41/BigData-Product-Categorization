import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark import StorageLevel
from pyspark.sql.functions import (
    col, count, from_json, regexp_extract, trim, when
)
from pyspark.sql.types import StructType, StructField, StringType

# Start Spark
spark = SparkSession.builder \
    .appName("ProductCategorization_Preprocessing") \
    .master("local[*]") \
    .config("spark.driver.memory", "8g") \
    .config("spark.sql.shuffle.partitions", "32") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print(
    "Hadoop Version:",
    spark.sparkContext._jvm.org.apache.hadoop.util.VersionInfo.getVersion()
)
# Load data (train + validation together: the dashboard and EDA describe the WHOLE dataset)
df = spark.read.parquet("data/train.parquet", "data/validation.parquet")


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

# Keep the cleaned data on disk/memory so the next steps do not re-parse the JSON each time
clean_df = clean_df.persist(StorageLevel.MEMORY_AND_DISK)

total_rows = clean_df.count()
print("Total Records:", total_rows)

# Check missing values (one pass over the data instead of one pass per column)
print("Missing Values:")
missing_row = clean_df.agg(*[
    count(when(col(c).isNull() | (trim(col(c)) == ""), 1)).alias(c)
    for c in clean_df.columns
]).first()
for column in clean_df.columns:
    print(column, ":", missing_row[column])

# Save processed data
# With millions of rows, clean_df.toPandas() would pull everything into driver
# memory and crash. Instead we stream the rows in batches into ONE parquet file
# with PyArrow (this also avoids Spark's Hadoop writer, which is fragile on Windows).
import pyarrow as pa
import pyarrow.parquet as pq

output_path = os.path.abspath("processed_data_test.parquet")
tmp_path = output_path + ".tmp"
columns = clean_df.columns
schema = pa.schema([(c, pa.string()) for c in columns])
BATCH_SIZE = 200_000

written = 0
batch = {c: [] for c in columns}
with pq.ParquetWriter(tmp_path, schema) as writer:
    for row in clean_df.toLocalIterator(prefetchPartitions=True):
        for c in columns:
            batch[c].append(row[c])
        if len(batch[columns[0]]) >= BATCH_SIZE:
            writer.write_table(pa.table(batch, schema=schema))
            written += len(batch[columns[0]])
            batch = {c: [] for c in columns}
            print(f"  written {written:,} / {total_rows:,}", flush=True)
    if batch[columns[0]]:
        writer.write_table(pa.table(batch, schema=schema))
        written += len(batch[columns[0]])

os.replace(tmp_path, output_path)

print("Saved successfully:", output_path)
print("Rows:", written)

print("Preprocessing completed successfully!")

spark.stop()
