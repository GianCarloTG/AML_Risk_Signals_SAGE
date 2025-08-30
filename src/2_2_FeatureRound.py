import numpy as np
from pyspark.sql import SparkSession

from pyspark.sql.functions import udf,col, lit, count, when
from pyspark.sql import Window
import time

spark = SparkSession.builder.getOrCreate()

module_1k = 1000
module_10k = 10000

frequency = 10
large_amount = 10000

toDrop = ['module_1k', 'module_10k', 'frequency', 'large_amount']

type_dataset = ['HI-Small','LI-Small','HI-Medium','LI-Medium']

base_path = '/vast.mnt/home/20242222/thesis_spark/data/1_preprocess/pre_processed_'

for dataset in type_dataset:
    print(dataset)
    start_time = time.time()
    df = spark.read.parquet(base_path + dataset)
    
    window = Window.partitionBy("FromAccount")
    cond_1k = (col("module_1k") == 0)
    cond_10k = (col("module_10k") == 0)
    cond_large = (col("AmountReceived_USD")>large_amount)
    cond_round_behave = (col('large_amount') == 1) | (col('frequency')>frequency)
    
    df = df.withColumn('module_1k',  col('AmountReceived_USD') % lit(module_1k))\
           .withColumn('module_10k', col('AmountReceived_USD') % lit(module_10k))\
           .withColumn('frequency', count(when(cond_1k | cond_10k, 1)).over(window))\
           .withColumn('large_amount',when(cond_large, lit(1)).otherwise(0))\
           .withColumn('round_behave', when(cond_round_behave, lit(1)).otherwise(0))
    
    df = df.select('index','round_behave','Time')
    
    df.repartition(1)\
                   .write.mode('overwrite')\
                   .partitionBy('Time')\
                   .parquet(f'/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_2round_behave_{dataset}')
    duration = time.time() - start_time
    print(dataset,'Round Behave Time:', duration)