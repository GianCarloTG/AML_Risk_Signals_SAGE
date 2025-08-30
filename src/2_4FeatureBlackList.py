import numpy as np
from pyspark.sql import SparkSession

from pyspark.sql.functions import udf,col, lit, create_map
from itertools import chain
import time

spark = SparkSession.builder.getOrCreate()

base_path = '/vast.mnt/home/20242222/thesis_spark/data/1_preprocess/pre_processed_'

type_dataset = ['HI-Small','LI-Small','HI-Medium','LI-Medium']

gray_black_list = {
    "US Dollar": 0,
    "Euro": 0,
    "Yuan": 0,
    "Yen": 0,
    "Rupee": 0,
    "Ruble": 0,
    "UK Pound": 0,
    "Canadian Dollar": 0,
    "Australian Dollar": 0,
    "Mexican Peso": 0,
    "Brazil Real": 0,
    "Swiss Franc": 0,
    "Shekel": 0,
    "Saudi Riyal": 0,
    "Bitcoin": 1
}
# https://www.fatf-gafi.org/en/countries/black-and-grey-lists.html

corruption_list = {
    "US Dollar": 65,
    "Euro": 69,
    "Yuan": 43,
    "Yen": 71,
    "Rupee": 38,
    "Ruble": 22,
    "UK Pound": 53,
    "Canadian Dollar": 75,
    "Australian Dollar": 77,
    "Mexican Peso": 26,
    "Brazil Real": 34,
    "Swiss Franc": 81,
    "Shekel": 64,
    "Saudi Riyal": 59,
    "Bitcoin": 1
}
# https://www.fatf-gafi.org/en/countries/black-and-grey-lists.html

for dataset in type_dataset:
    print(dataset)
    start_time = time.time()
    folder_path = f'/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_3RFM_{dataset}'
    dfIni = spark.read.parquet(base_path + dataset)
    
    mapping_blacklist = create_map([lit(x) for x in chain(*gray_black_list.items())])
    mapping_corruption = create_map([lit(x) for x in chain(*corruption_list.items())])

    # mapping_tax = create_map([lit(x) for x in chain(*tax_rate.items())])
    
    dfIni = dfIni.withColumn("black_graylist", mapping_blacklist[col("PaymentCurrency")])\
                 .withColumn("corruption_index", mapping_corruption[col("PaymentCurrency")])
    
    dfIni = dfIni.select('index','black_graylist','corruption_index','Time')
    
    dfIni.repartition(1)\
               .write.mode('overwrite')\
               .partitionBy('Time')\
               .parquet(f'/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_4BList_{dataset}')
    duration = time.time() - start_time
    print(dataset,'BlackList Time:', duration)