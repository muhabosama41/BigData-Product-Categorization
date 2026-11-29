from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, count, desc, countDistinct
)

# 1. Create Spark Session
spark = SparkSession.builder \
    .appName("Product Categorization EDA") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

print("\n========== PRODUCT CATEGORIZATION EDA ==========\n")

# 2. Load Processed Data
df = spark.read.parquet("processed_data_test.parquet")

print("Dataset Shape:")
print("Rows:", df.count())
print("Columns:", len(df.columns))

# 3. Main Categories Distribution
print("\n========== L0 CATEGORY DISTRIBUTION ==========\n")

l0_distribution = df.groupBy("L0_category") \
    .agg(count("*").alias("total_products")) \
    .orderBy(desc("total_products"))

l0_distribution.show(30, truncate=False)

# 4. Category Levels Analysis
levels = [
    "L0_category",
    "L1_category",
    "L2_category",
    "L3_category",
    "L4_category"
]

print("\n========== CATEGORY HIERARCHY ==========\n")

for level in levels:
    print(f"\n{level}")
    print("Unique Categories:", df.select(level).distinct().count())

# 5. Top 10 Brands
print("\n========== TOP 10 BRANDS ==========\n")

df.groupBy("brand") \
    .agg(count("*").alias("total_products")) \
    .orderBy(desc("total_products")) \
    .show(10, truncate=False)

# 6. Top 10 Stores
print("\n========== TOP 10 STORES ==========\n")

df.groupBy("store") \
    .agg(count("*").alias("total_products")) \
    .orderBy(desc("total_products")) \
    .show(10, truncate=False)

# 7. Category Distribution at L1
print("\n========== TOP 15 SUBCATEGORIES ==========\n")

df.groupBy("L1_category") \
    .agg(count("*").alias("total_products")) \
    .orderBy(desc("total_products")) \
    .show(15, truncate=False)

# 8. Save EDA Results
l0_distribution.toPandas().to_csv(
    "category_distribution.csv",
    index=False
)

print("\nEDA Completed Successfully!")

spark.stop()