import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark import StorageLevel

from pyspark.sql.functions import (
    col, count, from_json, regexp_extract,
    trim, when, lit
)

from pyspark.sql.types import StructType, StructField, StringType


# ==========================================
# 1. START SPARK
# ==========================================

spark = SparkSession.builder \
    .appName("ProductCategorization_Preprocessing") \
    .master("local[*]") \
    .config("spark.driver.memory", "8g") \
    .config("spark.sql.shuffle.partitions", "32") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

print("Hadoop Version:",
      spark.sparkContext._jvm.org.apache.hadoop.util.VersionInfo.getVersion())


# ==========================================
# 2. LOAD DATA
# ==========================================

df = spark.read.parquet(
    "data/train.parquet",
    "data/validation.parquet"
)


# ==========================================
# 3. DEFINE JSON SCHEMA
# ==========================================

target_schema = StructType([
    StructField("details_Brand", StringType(), True),
    StructField("L0_category", StringType(), True),
    StructField("L1_category", StringType(), True),
    StructField("L2_category", StringType(), True),
    StructField("L3_category", StringType(), True),
    StructField("L4_category", StringType(), True)
])


# ==========================================
# 4. PARSE TARGET JSON
# ==========================================

df = df.withColumn(
    "parsed_target",
    from_json(col("target"), target_schema)
)


# ==========================================
# 5. EXTRACT PRODUCT INFORMATION
# ==========================================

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


# ==========================================
# 6. EXTRACT CATEGORIES
# ==========================================

df = df.withColumn(
    "brand",
    col("parsed_target.details_Brand")
)

for level in ["L0", "L1", "L2", "L3", "L4"]:
    df = df.withColumn(
        f"{level}_category",
        col(f"parsed_target.{level}_category")
    )


# ==========================================
# 7. SELECT FINAL COLUMNS
# ==========================================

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


# ==========================================
# 8. INITIAL DATA INSPECTION
# ==========================================

print("\nCleaned Data Schema:")
clean_df.printSchema()

print("\nSample Cleaned Records:")
clean_df.show(5, truncate=False)

clean_df = clean_df.persist(StorageLevel.MEMORY_AND_DISK)

initial_rows = clean_df.count()

print("\nInitial Total Records:", initial_rows)


# ==========================================
# 9. MISSING VALUES DETECTION
# ==========================================

def missing_values_report(data, title):

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    missing_row = data.agg(*[
        count(
            when(
                col(c).isNull() | (trim(col(c)) == ""),
                1
            )
        ).alias(c)

        for c in data.columns
    ]).first()

    total = data.count()

    for column in data.columns:

        missing_count = missing_row[column]

        percentage = (
            missing_count / total * 100
            if total > 0 else 0
        )

        print(
            f"{column}: {missing_count:,} "
            f"({percentage:.2f}%)"
        )

    return missing_row


missing_before = missing_values_report(
    clean_df,
    "MISSING VALUES BEFORE HANDLING"
)


# ==========================================
# 10. NORMALIZE EMPTY VALUES
# ==========================================

for c in clean_df.columns:

    clean_df = clean_df.withColumn(
        c,
        when(
            col(c).isNull() | (trim(col(c)) == ""),
            lit(None).cast("string")
        ).otherwise(trim(col(c)))
    )


# ==========================================
# 11. REMOVE ROWS WITH MISSING ESSENTIAL DATA
# ==========================================

before_filter = clean_df.count()

clean_df = clean_df.filter(
    col("product_title").isNotNull() &
    col("L0_category").isNotNull()
)

after_filter = clean_df.count()

removed_rows = before_filter - after_filter

print("\nEssential Missing Values Handling:")
print("Rows Before Filtering:", before_filter)
print("Rows Removed:", removed_rows)
print("Rows Remaining:", after_filter)


# ==========================================
# 12. HANDLE OPTIONAL CATEGORICAL FEATURES
# ==========================================

clean_df = clean_df.fillna({
    "store": "Unknown Store",
    "manufacturer": "Unknown Manufacturer",
    "brand": "Unknown Brand"
})


# ==========================================
# 13. MISSING VALUES AFTER HANDLING
# ==========================================

missing_after = missing_values_report(
    clean_df,
    "MISSING VALUES AFTER HANDLING"
)


# ==========================================
# 14. SAVE PROCESSED DATA
# ==========================================

import pyarrow as pa
import pyarrow.parquet as pq

output_path = os.path.abspath("processed_data_test.parquet")

tmp_path = output_path + ".tmp"

columns = clean_df.columns

schema = pa.schema([
    (c, pa.string())
    for c in columns
])

BATCH_SIZE = 200_000

written = 0

batch = {
    c: [] for c in columns
}

with pq.ParquetWriter(tmp_path, schema) as writer:

    for row in clean_df.toLocalIterator(
        prefetchPartitions=True
    ):

        for c in columns:
            batch[c].append(row[c])

        if len(batch[columns[0]]) >= BATCH_SIZE:

            writer.write_table(
                pa.table(batch, schema=schema)
            )

            written += len(batch[columns[0]])

            batch = {
                c: [] for c in columns
            }

            print(
                f"Written {written:,} / {after_filter:,}",
                flush=True
            )

    if batch[columns[0]]:

        writer.write_table(
            pa.table(batch, schema=schema)
        )

        written += len(batch[columns[0]])

os.replace(tmp_path, output_path)


# ==========================================
# 15. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("PREPROCESSING SUMMARY")
print("=" * 60)

print("Initial Records:", initial_rows)
print("Removed Records:", removed_rows)
print("Final Records:", written)

print("Saved Successfully:", output_path)

print("\nPreprocessing Completed Successfully!")

clean_df.unpersist()

spark.stop()