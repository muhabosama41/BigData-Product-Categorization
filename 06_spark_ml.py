import os
import json

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import StructType, StructField, StringType

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    RegexTokenizer,
    StopWordsRemover,
    HashingTF,
    IDF,
    StringIndexer
)
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# =========================
# 1. Spark Session
# =========================

spark = SparkSession.builder \
    .appName("ProductCategorizationML") \
    .master("local[*]") \
    .config("spark.driver.memory", "8g") \
    .config("spark.sql.shuffle.partitions", "32") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

print("\n========== PRODUCT CATEGORIZATION ML ==========\n")

# =========================
# 2. Load Data
# =========================

train_raw = spark.read.parquet("data/train.parquet")
valid_raw = spark.read.parquet("data/validation.parquet")

# Quick trial run on a fraction of the data, e.g. (PowerShell):  $env:TRAIN_SAMPLE = "0.05"
# Leave it unset for the real run on the full dataset.
sample_fraction = float(os.environ.get("TRAIN_SAMPLE", "1.0"))
if sample_fraction < 1.0:
    train_raw = train_raw.sample(fraction=sample_fraction, seed=42)
    valid_raw = valid_raw.sample(fraction=sample_fraction, seed=42)
    print(f"TRAIN_SAMPLE={sample_fraction}: using a random sample of the data")

train_rows = train_raw.count()
valid_rows = valid_raw.count()
print("Training Rows:", train_rows)
print("Validation Rows:", valid_rows)

# =========================
# 3. Extract Product Title
# =========================

train_df = train_raw.withColumn(
    "product_text",
    col("input")
)

valid_df = valid_raw.withColumn(
    "product_text",
    col("input")
)

# =========================
# 4. Extract L0 Category
# =========================

target_schema = StructType([
    StructField("L0_category", StringType(), True)
])

train_df = train_df.withColumn(
    "target_json",
    from_json(col("target"), target_schema)
).withColumn(
    "label",
    col("target_json.L0_category")
)

valid_df = valid_df.withColumn(
    "target_json",
    from_json(col("target"), target_schema)
).withColumn(
    "label",
    col("target_json.L0_category")
)

train_df = train_df.filter(col("label").isNotNull())
valid_df = valid_df.filter(col("label").isNotNull())

# =========================
# 5. Feature Engineering
# =========================

tokenizer = RegexTokenizer(
    inputCol="product_text",
    outputCol="words",
    pattern="\\W+"
)

remover = StopWordsRemover(
    inputCol="words",
    outputCol="filtered_words"
)

hashing_tf = HashingTF(
    inputCol="filtered_words",
    outputCol="raw_features",
    numFeatures=1 << 16
)

idf = IDF(
    inputCol="raw_features",
    outputCol="features"
)

label_indexer = StringIndexer(
    inputCol="label",
    outputCol="indexedLabel",
    handleInvalid="skip"
)

# =========================
# 6. Logistic Regression
# =========================

lr = LogisticRegression(
    featuresCol="features",
    labelCol="indexedLabel",
    maxIter=30,
    regParam=0.01
)

pipeline = Pipeline(stages=[
    tokenizer,
    remover,
    hashing_tf,
    idf,
    label_indexer,
    lr
])

# =========================
# 7. Train Model
# =========================

print("\nTraining Model...")

model = pipeline.fit(train_df)

print("Training Completed!")

# =========================
# 8. Predictions
# =========================

predictions = model.transform(valid_df)

print("\nSample Predictions:")

predictions.select(
    "product_text",
    "label",
    "prediction"
).show(10, truncate=60)

# =========================
# 9. Evaluation
# =========================

evaluator = MulticlassClassificationEvaluator(
    labelCol="indexedLabel",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = evaluator.evaluate(predictions)

print("\n========== MODEL RESULTS ==========")
print(f"Accuracy: {accuracy * 100:.2f}%")

# Save the real metrics so the dashboard shows them instead of a hard-coded number
os.makedirs("models", exist_ok=True)
with open(os.path.join("models", "metrics.json"), "w") as f:
    json.dump({
        "accuracy": accuracy,
        "train_rows": train_rows,
        "validation_rows": valid_rows,
        "sample_fraction": sample_fraction,
    }, f, indent=2)

# =========================
# 10. Save Model
# =========================

# =========================
# 10. Save Model
# =========================

import os

model_path = os.path.abspath("models/product_classifier")

os.makedirs(os.path.dirname(model_path), exist_ok=True)

try:
    model.write().overwrite().save(model_path)
    print("\nModel Saved Successfully!")
    print("Path:", model_path)

except Exception as e:
    print("\nModel saving failed:")
    print(str(e))

spark.stop()

print("\nMachine Learning Completed!")