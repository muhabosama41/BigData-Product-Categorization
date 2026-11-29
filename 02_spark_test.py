import os
import sys

# Force Spark workers to use the same Python interpreter
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession

# Create Spark Session
spark = SparkSession.builder \
    .appName("ProductCategorization") \
    .master("local[*]") \
    .getOrCreate()

print("Python Version:", sys.version)
print("Python Executable:", sys.executable)
print("Spark Version:", spark.version)

# Create sample data
data = [
    ("Samsung Galaxy", "Electronics"),
    ("Nike Shoes", "Fashion"),
    ("Wooden Table", "Furniture")
]

columns = ["Product", "Category"]

df = spark.createDataFrame(data, columns)

df.show()

spark.stop()
