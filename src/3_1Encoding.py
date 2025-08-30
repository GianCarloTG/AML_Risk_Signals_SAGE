from optbinning import OptimalBinning

import numpy as np
import pandas as pd
import collections
import warnings
from functools import reduce

warnings.filterwarnings("ignore")

def formateaTablaWOEIV(df, flagTotal = False):
    df = dfWOEIV.copy()
    df['Bin'] = df['Bin'].astype(str)
    df["row_num"]  = df.groupby(['VARIABLE']).cumcount()
    df["row_num"] = df["row_num"].astype(str).str.zfill(2)
    df['CLAVE'] = df['row_num'] + '.- ' + df['Bin']
    if flagTotal == True:
        df.loc[df['Bin'].fillna('') == '', ['Bin', 'CLAVE']] = ['Total', '99.- Total']
    else:
        df.loc[df['Bin'].fillna('') == '', 'Count'] = 0
    df = df[df['Count'] >0].reset_index(drop = True)
    return df

def perform_bivariate_analysis(df, varNum, varCat, target='IsLaundering', dictSpecialCodes=None, dictUserSplits=None):
    if dictSpecialCodes is None:
        dictSpecialCodes = {}
    if dictUserSplits is None:
        dictUserSplits = {}

    dictOB = {}
    dfWOEIV = pd.DataFrame()
    empty_cols = []

    for col in (set(df.columns) & (set(varNum) | set(varCat))):
        if len(df[col].unique()) <= 2:
            print('skipped:\t',col)
            empty_cols.append(col)
            continue

        print(col)
        x = df[col].values
        y = df[target]

        dtype = "numerical" if col in varNum else "categorical"
        optb = OptimalBinning(
            name=col,
            dtype=dtype,
            solver="cp",
            monotonic_trend='auto_asc_desc',
            special_codes=dictSpecialCodes.get(col),
            user_splits=dictUserSplits.get(col)
        )
        optb.fit(x, y)

        dictOB[col] = optb

        dfWOEIVAux = optb.binning_table.build()
        dfWOEIVAux['VARIABLE'] = col
        dfWOEIV = pd.concat([dfWOEIV, dfWOEIVAux], ignore_index=True)

    return dictOB, dfWOEIV, empty_cols
                                       
identifier_cols = ['FromAccount', 'Timestamp', 'ToAccount','Time','index']
varNum = ['AmountReceived_USD','cash_score', 'cash_ratio_uns', 'round_behave', 'num_occurences',
       'ranking', 'Average_num_ops_daily',
       'Average_amount_daily', 'Total_amount_daily', 'Max_amount_daily',
       'Total_amount', 'STD_amount', 'large_amount', 'black_graylist',
       'corruption_index', 'shell_score_uns','RapidMovementFlag','degree']
varCat = ['FromBank', 'ToBank', 'PaymentFormat','PaymentCurrency', 'pattern', 'least_freq_type', 'most_freq_type']
target = 'IsLaundering'

base_path = '/vast.mnt/home/20242222/thesis_spark/data/1_preprocess/pre_processed_'
type_dataset = ['LI-Medium']#['HI-Small','LI-Small','etherium','libra']#'libra','etherium','HI-Small'

for dataset in type_dataset:
    print(dataset)
    if True:
        df0 = pd.read_parquet(base_path + dataset)
        df1 = pd.read_parquet(f'/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_1cash_{dataset}')
        df1.drop('Time', axis=1, inplace=True)
        df2 = pd.read_parquet(f'/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_2round_behave_{dataset}')
        df2.drop('Time', axis=1, inplace=True)
        df3 = pd.read_parquet(f'/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_3RFM_{dataset}')
        df3.drop('Time', axis=1, inplace=True)
        df4 = pd.read_parquet(f'/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_4BList_{dataset}')
        df4.drop('Time', axis=1, inplace=True)
        df5 = pd.read_parquet(f'/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_5Shell_opt{dataset}')
        df5.drop('Time', axis=1, inplace=True)
        df6 = pd.read_parquet(f'/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_6RapMov_{dataset}')
        df6.drop('Time', axis=1, inplace=True)
        
        dfs = [df0, df1, df2, df3, df4, df5, df6]
        df = reduce(lambda left, right: pd.merge(left, right, on='index'), dfs)
        
        df['IsLaundering'] = df['IsLaundering'].fillna(0)
        df['IsLaundering'] = df['IsLaundering'].astype(int)

        dictOB, dfWOEIV, empty_cols = perform_bivariate_analysis(df, varNum, varCat, target='IsLaundering')
        
        variables_binned = list(dfWOEIV.VARIABLE.unique())
        skipped_cols = [col for col in varNum + varCat if col not in variables_binned]
        
        
        for variable in variables_binned:
            try:
                df[variable + '_WOE_OB'] = dictOB[variable].transform(df[variable])
                valorNuloWOE = dfWOEIV.loc[ ( dfWOEIV['VARIABLE'] == variable ) & ( dfWOEIV['Bin'] == 'Missing' ), 'WoE'].values[0]
                df.loc[df[variable].isnull(), variable + '_WOE_OB'] = valorNuloWOE
            except:
                df[variable + '_WOE_OB'] = dictOB[variable].transform(df[variable])
        for variable in skipped_cols:
            df[variable + '_WOE_OB'] = 0
            
        print(df.columns)
        to_keep = [col for col in df.columns if col[-6:]=='WOE_OB']
        print('-------------------------')
        df = df[to_keep + identifier_cols + [target]]
        print(df.columns)
        print('-------------------------')
        dfWOEIV = formateaTablaWOEIV(dfWOEIV)
        dfWOEIV.to_parquet(f'/vast.mnt/home/20242222/thesis_spark/data/3_encoding/OPT/dfWOEIV_3_Encoded_{dataset}.parquet')
        df.to_parquet(f'/vast.mnt/home/20242222/thesis_spark/data/3_encoding/OPT/3_Encoded_{dataset}.parquet')