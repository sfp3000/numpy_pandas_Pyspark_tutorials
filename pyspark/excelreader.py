"""from pyspark.sql import SparkSession
import findspark
findspark.init(r"C:\python311\Lib\site-packages\pyspark")

spark = SparkSession.builder \
    .appName("ExcelReader") \
    .config("spark.jars.packages", "com.crealytics:spark-excel_2.12:3.5.0_0.18.7") \
    .getOrCreate()



df_excel = spark.read.format("com.crealytics.spark.excel") \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .load("data/sample.xlsx")



print("*"*80)
df_excel.show()
print("*"*80)
df_excel.printSchema()
"""
#Gemini
"""
from pyspark.sql import SparkSession
import findspark
findspark.init(r"C:\python311\Lib\site-packages\pyspark")

# findspark is removed for a cleaner setup

# --- Recommended Spark Setup (use a current and tested version) ---
# Check the latest dependency version on Maven Central or GitHub for
# 'crealytics/spark-excel'. The version below is for Spark 3.5.0/Scala 2.12.
excel_package = "com.crealytics:spark-excel_2.12:3.5.0_0.18.7"

spark = SparkSession.builder \
    .appName("ExcelReader") \
    .config("spark.jars.packages", excel_package) \
    .getOrCreate()

# --- Use an ABSOLUTE PATH for reliable testing ---
# IMPORTANT: Replace with the actual path to your Excel file
file_path = "data/sample.xlsx"

try:
    df_excel = spark.read.format("com.crealytics.spark.excel") \
        .option("header", "true") \
        .option("inferSchema", "true") \
        .load(file_path)

    print("*"*80)
    df_excel.show()
    print("*"*80)
    df_excel.printSchema()

except Exception as e:
    print(f"An error occurred during Excel reading: {e}")

finally:
    spark.stop()

"""
# from pyspark.sql import SparkSession
# import findspark
# findspark.init(r"C:\python311\Lib\site-packages\pyspark")
#
# spark = SparkSession.builder \
#     .appName("ExcelReader") \
#     .getOrCreate()
#
# df = spark.read.format("com.crealytics.spark.excel") \
#     .option("header", "true") \
#     .option("inferSchema", "true") \
#     .load("data\sample.xlsx")
#
# df.show()
# df.printSchema()
#This code worked
from pyspark.sql import SparkSession
import findspark
findspark.init(r"C:\python311\Lib\site-packages\pyspark")

excel_package = "com.crealytics:spark-excel_2.12:3.5.0_0.20.3"

spark = SparkSession.builder \
    .appName("ExcelReader") \
    .config("spark.jars.packages", excel_package) \
    .getOrCreate()
df = spark.read.format("com.crealytics.spark.excel") \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .load("data/sample.xlsx")

df.show()
df.printSchema()