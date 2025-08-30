from itertools import chain
import os

from pyspark.sql import SparkSession
from pyspark import SparkConf
from pyspark.sql.functions import col, lit, create_map, count, when,coalesce, sum
from pyspark.sql import Window
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.regression import LinearRegression
import time

spark = SparkSession.builder.getOrCreate()

base_path = '/vast.mnt/home/20242222/thesis_spark/data/1_preprocess/pre_processed_'

type_dataset = ['HI-Small','LI-Small','HI-Medium','LI-Medium']

toDrop = ['tax','bank','crime','cash_count','total_count','cash_rate','features','scaled_features','prediction','cash_count_acc']

tax_rate = {
    "US Dollar": 0.12,
    "Euro": 0.4,
    "Yuan": 0.2,
    "Yen": 0.24,
    "Rupee": 0.05,
    "Ruble": 0.13,
    "UK Pound": 0.2,
    "Canadian Dollar": 0.3,
    "Australian Dollar": 0.325,
    "Mexican Peso": 0.15,
    "Brazil Real": 0.075,
    "Swiss Franc": 0.0297,
    "Shekel": 0.14,
    "Saudi Riyal": 0,
    "Bitcoin": 0
}

banks_rate = {
    "US Dollar": 30,
    "Euro": 29.7,
    "Yuan": 19.8,
    "Yen": 33.9,
    "Rupee": 14.7,
    "Ruble": 24.6,
    "UK Pound": 25.2,
    "Canadian Dollar": 20.7,
    "Australian Dollar": 25.4,
    "Mexican Peso": 12.8,
    "Brazil Real": 17.9,
    "Swiss Franc": 37,
    "Shekel": 15.2,
    "Saudi Riyal": 8.2,
    "Bitcoin": 0
}
# https://fred.stlouisfed.org/series/DDAI02EZA643NWDB 

crime_rate = {
    "US Dollar": 6.8,
    "Euro": 1.3,
    "Yuan": 0.5,
    "Yen": 0.2,
    "Rupee": 2.9,
    "Ruble": 6.8,
    "UK Pound": 1,
    "Canadian Dollar": 2.1,
    "Australian Dollar": 0.7,
    "Mexican Peso": 28.2,
    "Brazil Real": 22.4,
    "Swiss Franc": 0.5,
    "Shekel": 1.94,
    "Saudi Riyal": 0.8,
    "Bitcoin": 0
}
# https://data.worldbank.org/indicator/VC.IHR.PSRC.P5?view=chart

for dataset in type_dataset:
    print(dataset)
    start_time = time.time()
    df = spark.read.parquet(base_path + dataset)
    
    mapping_tax = create_map([lit(x) for x in chain(*tax_rate.items())])
    mapping_banks = create_map([lit(x) for x in chain(*banks_rate.items())])
    mapping_crime = create_map([lit(x) for x in chain(*crime_rate.items())])
    df = df.withColumn("tax", mapping_tax[col("PaymentCurrency")])
    df = df.withColumn("bank", mapping_banks[col("PaymentCurrency")])
    df = df.withColumn("crime", mapping_crime[col("PaymentCurrency")])
    
    window = Window.partitionBy("PaymentCurrency")
    df = df.withColumn("cash_count", count(when(col("PaymentFormat") == "Cash", 1)).over(window))
    df = df.withColumn("total_count", count(col("PaymentFormat")).over(window))
    df = df.withColumn('cash_rate', coalesce( col('cash_count')/col('total_count'),lit(0)))
    df = df.withColumn("cash_rate", col("cash_rate").cast("double"))
    
    numeric_cols = ["tax", "bank","crime"]
    assembler = VectorAssembler(inputCols=numeric_cols, outputCol="features")
    df_assembled = assembler.transform(df)
    
    scaler = StandardScaler(inputCol="features", outputCol="scaled_features", withMean=True, withStd=True)
    scaler_model = scaler.fit(df_assembled)
    df_scaled = scaler_model.transform(df_assembled)
    
    lin_reg = LinearRegression(featuresCol="scaled_features", labelCol="cash_rate")
    model = lin_reg.fit(df_scaled)
    
    df_scaled = model.transform(df_scaled)
    df_scaled = df_scaled.withColumn('cash_score', col('prediction'))
    
    filter_pay = col("PaymentFormat") == "Cash"
    dfGB = df_scaled.groupBy(['FromAccount'])\
                    .agg(sum(when(filter_pay, col('AmountReceived_USD'))).alias('cash_sum_acc'),
                         sum(col('AmountReceived_USD')).alias('cash_sum'))
    
    dfGB = dfGB.withColumn('cash_ratio_uns', coalesce(col('cash_sum')/col('cash_sum_acc'),lit(0)))
    dfGB = dfGB.select('FromAccount', 'cash_ratio_uns')
    
    dfFinal = df_scaled.select([col for col in df_scaled.columns if col not in toDrop])
    dfFinal = dfFinal.join(dfGB, 'FromAccount', 'left')
    
    dfFinal = dfFinal.select('index', 'cash_ratio_uns','Time')
    
    dfFinal.write.mode('overwrite')\
               .partitionBy('Time')\
               .parquet(f'/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_1cash_{dataset}')
    duration = time.time() - start_time
    print(dataset,'Cash Behave Time:', duration)
    