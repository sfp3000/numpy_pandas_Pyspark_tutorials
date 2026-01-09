from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType
import findspark
findspark.init(r"C:/python311/Lib/site-packages/pyspark")
# Create Spark session with Avro support
# spark = SparkSession.builder \
#     .appName("AvroDemo") \
#     .config("spark.jars.packages", "org.apache.spark:spark-avro_2.12:3.4.0") \
#     .getOrCreate()
spark = SparkSession.builder \
    .appName("MyApp") \
    .config("spark.ui.port", "4050") \
    .getOrCreate()

# Create DataFrame with data
data = [
    ("Alice", 25, "NYC"),
    ("Bob", 30, "SF"),
    ("Charlie", 35, "LA")
]

schema = StructType([
    StructField("name", StringType(), True),
    StructField("age", IntegerType(), True),
    StructField("city", StringType(), True)
])

df = spark.createDataFrame(data, schema)

# Write as Avro
output_path = "my_avro_data.avro"
df.write.format("avro").mode("overwrite").save(output_path)

# Read it back
df_read = spark.read.format("avro").load(output_path)
df_read.show()

spark.stop()