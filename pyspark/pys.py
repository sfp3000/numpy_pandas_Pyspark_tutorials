import pyspark
from pyspark.sql import SparkSession
import findspark
findspark.init(r"C:/python311/Lib/site-packages/pyspark")

"""
spark = SparkSession.builder \
    .appName("XMLTest") \
    .config("spark.jars.packages", "com.databricks:spark-xml_2.12:0.15.0") \
    .getOrCreate()

df = (spark.read
        .format("xml")
        .option("rowTag", "book")
        .load("data/data2.xml"))

print("*"*80)
df.show(truncate=False)
print("*"*80)
df.printSchema()
"""
spark = SparkSession.builder \
    .appName("AvroReader") \
    .config("spark.jars.packages", "org.apache.spark:spark-avro_2.12:3.4.0") \
    .getOrCreate()

# If you have Spark 3.3.x, use: "org.apache.spark:spark-avro_2.12:3.3.0"
# If you have Spark 3.2.x, use: "org.apache.spark:spark-avro_2.12:3.2.0"

# Now read your Avro file
df_avro = spark.read.format("avro").load("data/avro.avro")
df_avro.show()

# Create a minimal SparkSession without any external packages
# from pyspark.sql import SparkSession
# spark = SparkSession.builder.appName("VersionCheck").getOrCreate()
# print(f"Spark version: {spark.version}")
# print(f"Scala version hint: {spark.sparkContext.version}")
# spark.stop()