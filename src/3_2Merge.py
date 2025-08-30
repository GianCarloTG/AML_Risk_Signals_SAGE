import pandas as pd
dataset = 'LI-Medium'


# === Step 1: Main DF ===
df =  pd.read_parquet(f'/vast.mnt/home/20242222/thesis_spark/data/3_encoding/OPT/3_Encoded_{dataset}.parquet')
df['IsLaundering'] = df['IsLaundering'].fillna(0).astype(int)

# === Step 2: Filter DF===
dfEnc = pd.read_parquet(f'/vast.mnt/home/20242222/thesis_spark/data/3_encoding/OPT/dfWOEIV_3_Encoded_{dataset}.parquet')
dfAgg = dfEnc.groupby('VARIABLE', as_index=False)['IV'].sum()
dfAgg = dfAgg[dfAgg['IV'] >= 0.02]

node_cols_raw = [
    'cash_ratio_uns', 'round_behave', 'most_freq_type', 'least_freq_type',
    'Average_num_ops_daily', 'Average_amount_daily', 'Total_amount_daily',
    'Max_amount_daily', 'Total_amount', 'STD_amount', 'large_amount',
    'shell_score_uns', 'RapidMovementFlag', 'black_graylist', 'corruption_index'
]

edge_cols_raw = [
    'PaymentFormat', 'AmountReceived_USD', 'AmountPaid_USD',
    'PaymentCurrency', 'ReceivingCurrency', 'pattern', 'degree'
]

# Keep only WOE-transformed columns with IV >= 0.02
node_cols = [col + '_WOE_OB' for col in dfAgg.VARIABLE.values if col in node_cols_raw]
edge_cols = [col + '_WOE_OB' for col in dfAgg.VARIABLE.values if col in edge_cols_raw]

base_path = '/vast.mnt/home/20242222/thesis_spark/data/1_preprocess/pre_processed_'
dfTime = pd.read_parquet(base_path + dataset)
dfTime = dfTime[['Timestamp','index']]
# === Step 4: Merge ===
df = df[node_cols + edge_cols + ['index', 'FromAccount', 'ToAccount', 'IsLaundering']]

# df = df.merge(dfGFP, how='left', on='index')
df = df.merge(dfTime, how='left', on='index')
# df = df.merge(ibm, how='left', on='index')
print(df.columns)
df.to_parquet(f'/vast.mnt/home/20242222/thesis_spark/data/4_graph/mergedv2_{dataset}.parquet')