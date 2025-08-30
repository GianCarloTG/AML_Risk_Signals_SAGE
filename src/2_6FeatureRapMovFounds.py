from pyspark.sql import SparkSession
from pyspark import SparkConf
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import time

spark = SparkSession.builder.getOrCreate()

type_dataset = ['HI-Small','LI-Small','HI-Medium','LI-Medium']
base_path = '/vast.mnt/home/20242222/thesis_spark/data/1_preprocess/pre_processed_'

for dataset in type_dataset:
    print(dataset)
    start_time = time.time()
    if dataset != 'libra':
        df = spark.read.parquet(base_path + dataset)

        # Ensure Timestamp is in timestamp format
        df = df.withColumn("Timestamp", F.col("Timestamp").cast("timestamp"))

        # INBOUND: Funds received
        inbound = df.select(
            F.col("ToAccount").alias("Account"),
            F.col("Timestamp").alias("InTime"),
            F.col("AmountReceived_USD").alias("AmountIn"),
        )

        # OUTBOUND: Funds sent out
        outbound = df.select(
            F.col("FromAccount").alias("Account"),
            F.col("ToAccount").alias("OutToAccount"),
            F.col("Timestamp").alias("OutTime"),
            F.col("AmountReceived_USD").alias("AmountOut"),
        )

        # Join inbound and outbound on Account
        joined = inbound.join(outbound, on="Account", how="inner")

        # Compute time difference in seconds
        joined = joined.withColumn(
            "TimeDiffSec",
            F.unix_timestamp("OutTime") - F.unix_timestamp("InTime")
        )

        # Filter where funds are moved out *after* receiving, and within 1 hour (3600s)
        rapid = joined.filter(
            (F.col("TimeDiffSec") >= 0) & (F.col("TimeDiffSec") <= 3600)
        )

        # Compute % of received funds moved out in the matched time window
        rapid = rapid.withColumn(
            "OutflowRatio",
            F.col("AmountOut") / F.col("AmountIn")
        )

        # Filter for significant movement: e.g., >= 80% of received funds
        suspicious = rapid.filter(F.col("OutflowRatio") >= 0.8)

        # Optional: Aggregate per account to get number of suspicious occurrences
        suspicious_accounts = suspicious.groupBy("Account").agg(
            F.count("*").alias("RapidOutflowEvents"),
            F.max("OutflowRatio").alias("MaxOutflowRatio"),
            F.max("TimeDiffSec").alias("MaxSpeedSeconds")
        ).withColumn("RapidMovementFlag", F.lit(1))

        # Join flag back to original dataframe
        df_flagged = df.join(
                            suspicious_accounts.select("Account", "RapidMovementFlag"),
                            df["ToAccount"] == suspicious_accounts["Account"],
                            how="left"
                        ).drop(suspicious_accounts["Account"]) \
                         .fillna({"RapidMovementFlag": 0})
        df_flagged = df_flagged.select('index', 'RapidMovementFlag','Time')
        
    else:
        df_flagged = spark.read.parquet(base_path + dataset)
        df_flagged = df_flagged.withColumn('RapidMovementFlag', F.lit(0))
        df_flagged = df_flagged.select('index', 'RapidMovementFlag','Time')
        
    df_flagged.repartition(1)\
               .write.mode('overwrite')\
               .partitionBy('Time')\
               .parquet(f'/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_6RapMov_{dataset}')
    duration = time.time() - start_time
    print(dataset,'Rap Mov Funds Time:', duration)

