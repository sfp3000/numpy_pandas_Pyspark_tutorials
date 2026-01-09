from pyspark.sql import SparkSession
import findspark
findspark.init(r"C:\python311\Lib\site-packages\pyspark")
import MySQLdb




# 1. Connect to MySQL with MySQLdb
conn = MySQLdb.connect(
    host="localhost",
    user="root",
    passwd="Mahnaz;589",
    db="stocks"
)

cursor = conn.cursor()
cursor.execute("SELECT * FROM intc")

# 2. Fetch all rows
rows = cursor.fetchall()

# 3. Get column names
colnames = [desc[0] for desc in cursor.description]

# 4. Close connection
cursor.close()
conn.close()

# 5. Create SparkSession
spark = SparkSession.builder.appName("MySQLdbReader").getOrCreate()

# 6. Convert Python rows into Spark DataFrame
df = spark.createDataFrame(rows, schema=colnames)

# 7. Show results
df.show(10)
df.printSchema()