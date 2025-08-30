import json
import time
import pandas as pd
from snapml import GraphFeaturePreprocessor


# Code belongs to https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml?resource=download&select=HI-Medium_Patterns.txt
base_path = '/vast.mnt/home/20242222/thesis_spark/data/1_preprocess/pre_processed_'
type_dataset = ['LI-Medium'] #'HI-Small','LI-Small','HI-Medium','

# Set the parameters for the GFP module
params = {
    "num_threads": 48,                  # number of software threads to be used
    "time_window": 24*3600,             # time window used if no pattern was specified (seconds)

    "vertex_stats": True,               # produce vertex statistics
    "vertex_stats_tw": 24*3600,
    # produce vertex statistics using the selected input columns (3:timestamp, 4:amount)
    "vertex_stats_cols": [3,4],

    # features: 0:fan,1:deg,2:ratio,3:avg,4:sum,5:min,6:max,7:median,8:var,9:skew,10:kurtosis
    "vertex_stats_feats": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],

    # fan in/out parameters
    "fan": True,
    "fan_tw": 24*3600,
    "fan_bins": [y+2 for y in range(4)],

    # in/out degree parameters
    "degree": True,
    "degree_tw": 24*3600,
    "degree_bins": [y+1 for y in range(4)],

    # scatter gather parameters
    "scatter-gather": True,
    "scatter-gather_tw": 6*3600,        # 6-hours
    "scatter-gather_bins": [y+2 for y in range(4)],

    # temporal cycle parameters
    "temp-cycle": True,
    "temp-cycle_tw": 24*3600,           # 1-day
    "temp-cycle_bins": [y+2 for y in range(4)],

    # length-constrained simple cycle parameters
    "lc-cycle": True,
    "lc-cycle_tw": 24*3600,
    "lc-cycle_len": 10,
    "lc-cycle_bins": [y+2 for y in range(4)]
}

def print_enriched_transaction(transaction, params):
    colnames = []

    # add raw features names
    colnames.append("index")
    colnames.append("FromAccount")
    colnames.append("ToAccount")
    colnames.append("Timestamp")
    colnames.append("AmountReceived_USD")


    # add features names for the graph patterns
    for pattern in ['fan', 'degree', 'scatter-gather', 'temp-cycle', 'lc-cycle']:
        if pattern in params:
            if params[pattern]:
                bins = len(params[pattern +'_bins'])
                if pattern in ['fan', 'degree']:
                    for i in range(bins-1):
                        colnames.append(pattern+"_in_bins_"+str(params[pattern +'_bins'][i])+"-"+str(params[pattern +'_bins'][i+1]))
                    colnames.append(pattern+"_in_bins_"+str(params[pattern +'_bins'][i+1])+"-inf")
                    for i in range(bins-1):
                        colnames.append(pattern+"_out_bins_"+str(params[pattern +'_bins'][i])+"-"+str(params[pattern +'_bins'][i+1]))
                    colnames.append(pattern+"_out_bins_"+str(params[pattern +'_bins'][i+1])+"-inf")
                else:
                    for i in range(bins-1):
                        colnames.append(pattern+"_bins_"+str(params[pattern +'_bins'][i])+"-"+str(params[pattern +'_bins'][i+1]))
                    colnames.append(pattern+"_bins_"+str(params[pattern +'_bins'][i+1])+"-inf")

    vert_feat_names = ["fan","deg","ratio","avg","sum","min","max","median","var","skew","kurtosis"]

    # add features names for the vertex statistics
    for orig in ['source', 'dest']:
        for direction in ['out', 'in']:
            # add fan, deg, and ratio features
            for k in [0, 1, 2]:
                if k in params["vertex_stats_feats"]:
                    feat_name = orig + "_" + vert_feat_names[k] + "_" + direction
                    colnames.append(feat_name)
            for col in params["vertex_stats_cols"]:
                # add avg, sum, min, max, median, var, skew, and kurtosis features
                for k in [3, 4, 5, 6, 7, 8, 9, 10]:
                    if k in params["vertex_stats_feats"]:
                        feat_name = orig + "_" + vert_feat_names[k] + "_col" + str(col) + "_" + direction
                        colnames.append(feat_name)

    return pd.DataFrame(transaction, columns=colnames)

for dataset in type_dataset:
    start_time = time.time()
    print(dataset)
    data = pd.read_parquet(base_path + dataset)
    data = data.sort_values(by="Timestamp", ascending=True)
    data["Timestamp"] = pd.to_datetime(data["Timestamp"])
    data["Timestamp"] = data["Timestamp"].values.astype(int) // 10**9
    min_timestamp = data["Timestamp"].min()
    data["Timestamp"] = data["Timestamp"] - min_timestamp

    data_to_preprocess = data[['index', "FromAccount", "ToAccount", "Timestamp", "AmountReceived_USD"]].copy()
    data_id = data['index'].values
    
    gp = GraphFeaturePreprocessor()
    gp.set_params(params)
    
    # Map source and target with integers for the GFP module
    src_dst_map = {}

    i = 0
    for src in data_to_preprocess["FromAccount"].unique():
        i += 1
        src_dst_map[src] = i

    for dst in data_to_preprocess["ToAccount"].unique():
        if src_dst_map.get(dst) is None:
            i += 1
            src_dst_map[dst] = i

    data_to_preprocess.loc[:, "FromAccount"] = data_to_preprocess["FromAccount"].map(src_dst_map)
    data_to_preprocess.loc[:, "ToAccount"] = data_to_preprocess["ToAccount"].map(src_dst_map)
    
    data_to_preprocess.loc[:, 'id'] = range(len(data_to_preprocess))
    X = data_to_preprocess.loc[:, ['id', 'FromAccount', 'ToAccount', 'Timestamp', 'AmountReceived_USD']]
    
    print("Raw dataset shape: ", X.shape)
    X = X.to_numpy()
    
    start_time = time.time()

    X_train_enriched = gp.fit_transform(X.astype('float64'))

    end_time = time.time()
    runtime = end_time - start_time

    print(f"Runtime: {runtime:.6f} seconds")
    print("\n")
    print("Enriched dataset shape: ", X_train_enriched.shape)
    enriched_dataset = print_enriched_transaction(X_train_enriched, gp.get_params())
    enriched_dataset['index'] = data_id
    
    enriched_dataset = enriched_dataset.loc[:, enriched_dataset.apply(pd.Series.nunique) != 1]
    
    data = data.merge(enriched_dataset, on='index', how='left')
    data.to_parquet(f'/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_6GFP_{dataset}')
    print('data_saved')
    duration = time.time() - start_time
    print(dataset,'GFP:', duration)