import numpy as np
from pyspark.sql import SparkSession

from pyspark.sql.functions import udf,col, lit, count, when, sum, mean, max, stddev, lag, expr, rank, desc, first, last
from pyspark.sql import Window
import time

print('RFM')
spark = SparkSession.builder.getOrCreate()

toDrop = ['time_prev', 'diff_time','tran_type']
type_dataset = ['HI-Small','LI-Small','HI-Medium','LI-Medium']

large_amount = 10000

base_path = '/vast.mnt/home/20242222/thesis_spark/data/1_preprocess/pre_processed_'

for dataset in type_dataset:
    print(dataset)
    start_time = time.time()
    df = spark.read.parquet(base_path + dataset)
    #window acc day
    column_list_r = ["FromAccount","Time"]
    window_day = Window.partitionBy(*column_list_r)
    
    #window acc
    window_tot = Window.partitionBy('FromAccount')
    
    
    # Frequency
    
    window_ts = Window.partitionBy('FromAccount').orderBy("Timestamp")
    df = df.withColumn("time_prev",lag('Timestamp').over(window_ts))
    
    window_rank = window_tot.orderBy(desc("num_occurences"))
    dfGB = df.groupBy(['FromAccount', 'PaymentFormat']).agg(count('ToAccount').alias('num_occurences'))
    dfGB = dfGB.withColumn('ranking', rank().over(window_rank))
    dfGB = dfGB.withColumnRenamed('PaymentFormat','tran_type')
    dfGB = dfGB.withColumn("most_freq_type", first("tran_type").over(window_tot))
    dfGB = dfGB.withColumn("least_freq_type", last("tran_type").over(window_tot))
    
    df = df.join(dfGB, ['FromAccount'], 'left')
    
    # Recency
    df = df.withColumn("Average_num_ops_daily", count(col('AmountReceived_USD')).over(window_day))
    
    # Amount
    df = df.withColumn("Average_amount_daily", mean(col('AmountReceived_USD')).over(window_day))
    df = df.withColumn("Total_amount_daily", sum(col('AmountReceived_USD')).over(window_day))
    df = df.withColumn("Max_amount_daily", max(col('AmountReceived_USD')).over(window_day))
    df = df.withColumn("Total_amount", sum(col('AmountReceived_USD')).over(window_tot))
    df = df.withColumn("STD_amount", stddev(col('AmountReceived_USD')).over(window_tot))
    df = df.withColumn("large_amount", when(col('AmountReceived_USD')>large_amount, lit(1)).otherwise(0))

    df = df.select('index', 'most_freq_type',
                   'least_freq_type','Average_num_ops_daily',
                  'Average_amount_daily','Total_amount_daily',
                  'Max_amount_daily','Total_amount',
                  'STD_amount','large_amount','Time')
    df = df.distinct()
    df.repartition(1)\
                   .write.mode('overwrite')\
                   .partitionBy('Time')\
                   .parquet(f'/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_3RFM_{dataset}')
    duration = time.time() - start_time
    print(dataset,'RFM Time:', duration)