from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType
import findspark
findspark.init(r"C:/python311/Lib/site-packages/pyspark")
import shutil
import os

# Create Spark session with Avro support
spark = SparkSession.builder \
    .appName("CreateAvroTest") \
    .config("spark.jars.packages", "org.apache.spark:spark-avro_2.12:3.4.0") \
    .getOrCreate()

# Create a simple DataFrame
data = [("Alice", 25, "NYC"),
        ("Bob", 30, "SF"),
        ("Charlie", 35, "LA")]
schema = StructType([
    StructField("name", StringType(), True),
    StructField("age", IntegerType(), True),
    StructField("city", StringType(), True)
])
df = spark.createDataFrame(data, schema)

print("Sample DataFrame:")
df.show()

# Save as Avro file
output_path = "test_data.avro"
df.write.format("avro").mode("overwrite").save(output_path)

print(f"✅ Created valid Avro file at: {output_path}")

# List files created (Spark creates a directory with part files)
# print("\nFiles created:")
# if os.path.exists(output_path):
#     for root, dirs, files in os.walk(output_path):
#         for file in files:
#             if file.endswith(".avro"):
#                 full_path = os.path.join(root, file)
#                 print(f"  - {full_path}")
#
#                 # Copy one part file for easy testing
#                 if "part-00000" in file:
#                     shutil.copy(full_path, "single_test.avro")
#                     print(f"✅ Copied to: single_test.avro")
#
# spark.stop()
from pyspark.sql import SparkSession

# Create Spark session with Avro support
spark = SparkSession.builder \
    .appName("ReadAvroTest") \
    .config("spark.jars.packages", "org.apache.spark:spark-avro_2.12:3.4.0") \
    .getOrCreate()

# Try reading the file we just created
df_test = spark.read.format("avro").load("single_test.avro")

print("✅ Successfully read Avro file!")
print(f"Schema: ")
df_test.printSchema()
print(f"Data: ")
df_test.show()

spark.stop()