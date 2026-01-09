from pyspark.sql import SparkSession
import findspark
findspark.init(r"C:/python311/Lib/site-packages/pyspark")
# Start Spark with Avro support
spark = SparkSession.builder \
    .appName("AvroExample") \
    .config("spark.jars.packages", "org.apache.spark:spark-avro_2.12:3.4.0") \
    .getOrCreate()
# Create a small sample DataFrame
data = [
    ("bk101", "Python Programming", 49.99),
    ("bk102", "Data Science Essentials", 59.99),
    ("bk103", "Web Development", 44.99)
]
columns = ["id", "title", "price"]
df = spark.createDataFrame(data, columns)
# Write DataFrame to Avro
df.write.format("avro").save("data/books_avro2.avro")

# Read it back from Avro
df_avro = spark.read.format("avro").load("data/books_avro2.avro")
df_avro.show(truncate=False)
df_avro.printSchema()
spark.stop()