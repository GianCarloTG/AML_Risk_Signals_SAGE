import pandas as pd
import numpy as np
import os
import shutil

from pyspark.sql import SparkSession
from pyspark import SparkConf
from pyspark.sql.functions import udf, col, mean, count, sum, stddev, approx_count_distinct, hour, avg, when, expr, least, greatest, broadcast
from pyspark.sql.types import LongType, IntegerType, StringType, DoubleType
import time

spark = SparkSession.builder.getOrCreate()
print('Shell')

type_dataset = ['HI-Medium','LI-Medium'] #'HI-Small','LI-Small',
 
base_path = '/vast.mnt/home/20242222/thesis_spark/data/1_preprocess/pre_processed_'

needed_cols = ['index', 'Time', 'FromAccount', 'ToAccount', 'AmountReceived_USD', 'timestamp']
toDrop = ['shell_from', 'shell_to']

for dataset in type_dataset:
    print(dataset)
    start_time = time.time()
    dfIni = spark.read.parquet(base_path + dataset).select(needed_cols).cache()

    in_tx = dfIni.groupBy("ToAccount").agg(
        count("*").alias("num_in_tx"),
        sum("AmountReceived_USD").alias("total_in_amount"),
        avg("AmountReceived_USD").alias("avg_in_amount"),
        stddev("AmountReceived_USD").alias("std_in_amount"),
        approx_count_distinct("FromAccount").alias("unique_senders")
    ).withColumnRenamed("ToAccount", "account")

    out_tx = dfIni.groupBy("FromAccount").agg(
        count("*").alias("num_out_tx"),
        sum("AmountReceived_USD").alias("total_out_amount"),
        avg("AmountReceived_USD").alias("avg_out_amount"),
        stddev("AmountReceived_USD").alias("std_out_amount"),
        approx_count_distinct("ToAccount").alias("unique_receivers")
    ).withColumnRenamed("FromAccount", "account")

    features = in_tx.join(out_tx, on="account", how="outer").na.fill(0)
    
    features = features.withColumn("retention_ratio", when(col("total_in_amount") == 0, 0)
                        .otherwise((col("total_in_amount") - col("total_out_amount")) / col("total_in_amount"))) \
                       .withColumn("flow_ratio", when((col("total_in_amount") + col("total_out_amount")) == 0, 0)
                                   .otherwise(least(col("total_in_amount"), col("total_out_amount")) /
                                              greatest(col("total_in_amount"), col("total_out_amount")))) \
                       .withColumn("partner_concentration_score", when(col("num_out_tx") == 0, 0)
                                   .otherwise(col("unique_receivers") / col("num_out_tx")))

    night_tx = dfIni.groupBy("FromAccount").agg(
        avg(when((hour("timestamp") < 8) | (hour("timestamp") > 18), 1).otherwise(0)).alias("night_tx_ratio")
    ).withColumnRenamed("FromAccount", "account")

    features = features.join(night_tx, on="account", how="left").na.fill(0)
    
    features = features.withColumn("shell_score_uns",
                                   0.3 * col("flow_ratio") +
                                   0.2 * (1 - col("retention_ratio")) +
                                   0.2 * (1 - col("partner_concentration_score")) +
                                   0.2 * col("night_tx_ratio") +
                                   0.1 * when(col("std_out_amount").isNull(), 1).otherwise(1 / (1 + col("std_out_amount"))))

    features = features.select(col('account').alias('Account'), col('shell_score_uns'))

    dfIni = dfIni.join(broadcast(features.withColumnRenamed("shell_score_uns", "shell_from")).alias("from_feat"), 
                       col("FromAccount") == col("from_feat.Account"), "left").drop("Account") \
                 .join(broadcast(features.withColumnRenamed("shell_score_uns", "shell_to")).alias("to_feat"), 
                       col("ToAccount") == col("to_feat.Account"), "left").drop("Account") \
                 .withColumn("shell_score_uns", greatest(col("shell_from"), col("shell_to"))) \
                 .drop(*toDrop)

    dfIni = dfIni.select('index', 'shell_score_uns', 'Time') \
                 .groupBy(['index', 'Time']).agg({'shell_score_uns': 'max'}) \
                 .dropna()

    dfIni.repartition(1).write.mode('overwrite').partitionBy('Time').parquet(f'/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_5Shell_opt{dataset}')
    
    duration = time.time() - start_time
    print(dataset, 'Shell Company opt:', duration)