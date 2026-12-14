import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, count, desc, countDistinct, trim, when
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

# Spark SQL + join: share of each category and how many have a known brand
df.createOrReplaceTempView("products")
totals = spark.sql("SELECT L0_category, COUNT(*) AS total FROM products GROUP BY L0_category")
branded = spark.sql("""SELECT L0_category, COUNT(*) AS with_brand FROM products
                       WHERE brand IS NOT NULL AND trim(brand) != '' GROUP BY L0_category""")
summary = totals.join(branded, "L0_category", "left").fillna(0, ["with_brand"]) \
    .orderBy(desc("total")).toPandas()
summary["brand_coverage"] = summary["with_brand"] / summary["total"]

# Missing values per column
row = df.agg(*[count(when(col(c).isNull() | (trim(col(c)) == ""), 1)).alias(c)
               for c in df.columns]).first()
missing = pd.Series(row.asDict(), name="missing")

os.makedirs("reports", exist_ok=True)
summary.to_csv("reports/category_summary.csv", index=False)
missing.to_csv("reports/missing_values.csv")
for series, name in [(summary.head(8).set_index("L0_category")["total"], "top_categories"),
                     (summary.head(8).set_index("L0_category")["brand_coverage"], "brand_coverage"),
                     (missing, "missing_values")]:
    ax = series.sort_values().plot.barh(figsize=(10, 5), title=name.replace("_", " ").title())
    ax.set_ylabel("")
    ax.figure.tight_layout()
    ax.figure.savefig(f"reports/{name}.png")
    plt.close(ax.figure)

# 8. Save EDA Results
l0_distribution.toPandas().to_csv(
    "category_distribution.csv",
    index=False
)

print("\nEDA Completed Successfully!")

spark.stop()