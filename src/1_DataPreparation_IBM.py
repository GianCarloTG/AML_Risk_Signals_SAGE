import pandas as pd
import datetime as dt
import re
import os

from pyspark.sql import SparkSession
from pyspark import SparkConf

from pyspark.sql.functions import udf,col, from_unixtime, unix_timestamp, to_date, lit,row_number
from pyspark.sql.types import LongType, IntegerType, StringType, DoubleType
from pyspark.sql.window import Window

spark = SparkSession.builder.getOrCreate()


path = '/vast.mnt/home/20242222/thesis_spark/data/raw/IBM/HI-Medium_Trans.csv'

minimum_amount = 100

exchange_rate = {
    "US Dollar": 1.0,
    "Euro": 0.8534,
    "Yuan": 6.6976,
    "Yen": 105.4,
    "Rupee": 73.444,
    "Ruble": 77.804,
    "UK Pound": 0.7742,
    "Canadian Dollar": 1.3193,
    "Australian Dollar": 1.4128,
    "Mexican Peso": 21.1431,
    "Brazil Real": 5.6465,
    "Swiss Franc": 0.9150,
    "Shekel": 3.3770,
    "Saudi Riyal": 3.7511,
    "Bitcoin": 0.0000841611
}

def convert_to_dollars(amount, currency):
    if currency in exchange_rate:
        return float(amount) / exchange_rate[currency]
    else:
        return None 

def ml_pattern(row):
    if row[:5] == 'BEGIN':
        match = re.search(r'(?<=\–|\-).*', row)
        return match.group(0)

def ml_extract_degree(row):
    if isinstance(row, str):  # Ensure input is a string
        match = re.search(r'\d+', row)  # Find first digit sequence
        return match.group(0) if match else 0  # Return digit if found, else 0
    return None

def extract_details(row):
    if isinstance(row, str):  
        match = re.search(r'^(.*?):', row)
        if match:
            return match.group(1)
        elif row:
            return row
        else:
            None
    return None

dfRaw = spark.read.option("header",True) \
             .csv(path)
# Casting

dfRaw = dfRaw.withColumn('Amount Received', dfRaw['Amount Received'].cast(LongType()))
dfRaw = dfRaw.withColumn('Receiving Currency', dfRaw["Receiving Currency"].cast(StringType()))

dfRaw = dfRaw.withColumn('Amount Paid', dfRaw['Amount Paid'].cast(LongType()))
dfRaw = dfRaw.withColumn('Payment Currency', dfRaw["Payment Currency"].cast(StringType()))

dfRaw = dfRaw.withColumn('Timestamp',
             from_unixtime(unix_timestamp('Timestamp', "yyyy/MM/dd HH:mm")).cast("timestamp"))

dfRaw = dfRaw.withColumn('Time', to_date(dfRaw['Timestamp'], 'yy.dd.MM'))

# UDF functions

currency_udf = udf(convert_to_dollars, DoubleType())

dfRaw = dfRaw.withColumn("AmountReceived_USD",
                         currency_udf(col("Amount Received"), col("Receiving Currency")))
dfRaw = dfRaw.withColumn("AmountPaid_USD",
                         currency_udf(col("Amount Paid"), col("Payment Currency")))
dfRaw = dfRaw.select('Timestamp',
                     'Time',
                     col('From Bank').alias('FromBank'),
                     col('Account2').alias('FromAccount'),
                     col('To Bank').alias('ToBank'),
                     col('Account4').alias('ToAccount'),
                     col('Payment Format').alias('PaymentFormat'),
                     col('Is Laundering').alias('IsLaundering'),
                     'AmountReceived_USD',
                     'AmountPaid_USD',
                     col('Payment Currency').alias('PaymentCurrency'),
                     col('Receiving Currency').alias('ReceivingCurrency'))

# Filters
filter_same_acc = dfRaw['FromAccount'] != dfRaw['ToAccount']
filter_ammount = ((dfRaw['AmountReceived_USD']> minimum_amount) | (dfRaw['AmountPaid_USD']> minimum_amount))

# Apply filters

initial_rows = dfRaw.count()
print('initial_rows:\t\t', initial_rows)

dfRaw = dfRaw.filter(filter_same_acc)
filter_acc_rows = dfRaw.count()
print('after_filter1_rows:\t', filter_acc_rows)


dfRaw = dfRaw.filter(filter_ammount)
filter_amo_rows = dfRaw.count()
print('after_filter2_rows:\t', filter_amo_rows)

dfPattern = pd.read_fwf('/vast.mnt/home/20242222/thesis_spark/data/raw/IBM/HI-Medium_Patterns.txt', header=None, names = ['dummy'])

dfPattern['raw_pattern'] = dfPattern['dummy'].apply(ml_pattern)
dfPattern['degree_raw'] = dfPattern['raw_pattern'].apply(ml_extract_degree)
dfPattern['pattern_name'] = dfPattern['raw_pattern'].apply(extract_details)
dfPattern['pattern'] = dfPattern['pattern_name'].ffill()
dfPattern['degree'] = dfPattern['degree_raw'].ffill()
dfPattern.drop(columns=['raw_pattern', 'degree_raw','pattern_name'], inplace = True)
dfPattern = dfPattern[dfPattern['dummy'].str[:4].str.match(r'^\d{4}$', na=False)]

exploded_cols = dfPattern['dummy'].str.split(',', expand=True)
dfPatternFinal = pd.concat([exploded_cols, dfPattern[['pattern', 'degree']]], axis=1)

dfPatternFinal.columns = ['Timestamp', 'From Bank', 'Account', 'To Bank', 'Account.1',
                           'Amount Received', 'Receiving Currency', 'Amount Paid',
                           'Payment Currency', 'Payment Format', 'Is Laundering', 'pattern','degree']
dfPatternFinal = dfPatternFinal.rename({'Account.1': 'Account1'}, axis=1)

dfPatternFinal['AmountReceived_USD'] = dfPatternFinal.apply(lambda row: convert_to_dollars(row['Amount Received'], row['Receiving Currency']), axis=1)
dfPatternFinal['AmountPaid_USD'] = dfPatternFinal.apply(lambda row: convert_to_dollars(row['Amount Paid'], row['Payment Currency']), axis=1)
dfPatternFinal.drop(columns=['Amount Received', 'Amount Paid'], inplace = True)
dfPatternFinal['Timestamp'] = pd.to_datetime(dfPatternFinal['Timestamp'])
dfPatternFinal['Time'] = dfPatternFinal['Timestamp'].dt.strftime('%Y%m%d').astype(int)
dfPatternFinal['Is Laundering'] = dfPatternFinal['Is Laundering'].replace('', float('nan')).fillna(0).astype(int)

# To spark
dfPatternFinal_spark = spark.createDataFrame(dfPatternFinal)
dfPatternFinal_spark = dfPatternFinal_spark.withColumn('Timestamp',
             from_unixtime(unix_timestamp('Timestamp', "yyyy/MM/dd HH:mm")).cast("timestamp"))
dfPatternFinal_spark = dfPatternFinal_spark.withColumn('Time', to_date(dfPatternFinal_spark['Timestamp'], 'yy.dd.MM'))

# Renaming

dfPatternFinal_spark = dfPatternFinal_spark.select('Timestamp',
                                             'Time',
                                             col('From Bank').alias('FromBank'),
                                             col('Account').alias('FromAccount'),
                                             col('To Bank').alias('ToBank'),
                                             col('Account1').alias('ToAccount'),
                                             col('Payment Format').alias('PaymentFormat'),
                                             col('Is Laundering').alias('IsLaundering'),
                                             'AmountReceived_USD',
                                             'AmountPaid_USD',
                                             col('Payment Currency').alias('PaymentCurrency'),
                                             col('Receiving Currency').alias('ReceivingCurrency'),
                                             'pattern',
                                             'degree')

# Checking that bot DF contains the same datatypes

for field in dfRaw.schema.fields:
    column_name = field.name
    column_type = field.dataType
    if column_name in dfPatternFinal_spark.columns:
        dfPatternFinal_spark = dfPatternFinal_spark.withColumn(column_name,
                                                               col(column_name).cast(column_type))

# Merge
dfFinal = dfRaw.join(dfPatternFinal_spark, how='left', on = list(dfRaw.columns))

# Create an index
window_spec = Window.orderBy(lit(1))
dfFinal = dfFinal.withColumn("index", row_number().over(window_spec) - 1)

dfFinal.repartition(1).write.mode('overwrite').partitionBy('Time').parquet('/vast.mnt/home/20242222/thesis_spark/data/1_preprocess/'+'pre_processed_HI-Medium')