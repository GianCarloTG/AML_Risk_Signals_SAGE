import pandas as pd
import numpy as np

from lightgbm import LGBMClassifier
from sklearn2pmml import sklearn2pmml
from sklearn2pmml.decoration import CategoricalDomain, ContinuousDomain
from sklearn2pmml.pipeline import PMMLPipeline

from sklearn.model_selection import train_test_split
# from sklearn.metrics import fbeta_score, roc_auc_score
from sklearn import metrics
import time


print('lgbm')
def lgbm_train_evaluate(X_train, y_train, X_test, y_test, params, model_path, gen_pmml=False):
        """ Evaluate an LightGBM configuration

        Args:
            X_train (np.ndarray): Training feature matrix
            y_train (np.ndarray): Training labels
            X_test (np.ndarray): Test feature matrix
            y_test (np.ndarray): Test labels
            params (dict): Model configuration
            model_path (string): Where to save the model

        Returns:
            score (float): Configuration score
        """

        lgb_params = params.copy()
        num_round = lgb_params['num_round']
        lgb_params.pop('num_round')

        lgb_params['objective'] = 'binary'
        lgb_params.pop('alpha')
        lgb_params.pop('gamma')

        early_stopping_rounds = 20
        if gen_pmml:
            lgbm_mdl = LGBMClassifier(**lgb_params,
                                        num_iterations=num_round)

            pmml_pipeline = PMMLPipeline([("classifier", lgbm_mdl)])
            pmml_pipeline.fit(X_train, y_train)

            sklearn2pmml(pmml_pipeline, model_path, with_repr=True)
            print("PMML Model saved to path", model_path, flush=True)

            z_test = pmml_pipeline.predict_proba(X_test)
            z_test = z_test[:,1] # probabilities of class 1
            preds = pmml_pipeline.predict(X_test)
        else:
            dtrain = lgb.Dataset(X_train, y_train, weight=None)
            dtest = lgb.Dataset(X_test, y_test, weight=None)

            bst = lgb.train(lgb_params,
                            dtrain,
                            num_boost_round=num_round,
                            valid_sets=[dtest],
                            callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds), lgb.log_evaluation(50)]
                            )

            # bst.save_model(model_path)
            # print("Txt model saved to path", model_path, flush=True)

            z_test = bst.predict(X_test)
            preds = np.round(z_test)  # 1: illicit, 0: licit

        score = metrics.fbeta_score(y_test, preds.astype(np.float64), beta=1, zero_division=0)
        precision =  metrics.precision_score(y_test, preds.astype(np.float64))
        recall = metrics.recall_score(y_test, preds.astype(np.float64))
        F1 = 2 * (precision * recall) / (precision + recall)
        F1_macro = metrics.f1_score(y_test,  preds.astype(np.float64), average='macro')
        gini = 2 * metrics.roc_auc_score(y_test, preds.astype(np.float64)) - 1
        auc_pr = metrics.average_precision_score(y_test, preds.astype(np.float64))
        auc = metrics.roc_auc_score(y_test, preds.astype(np.float64))
        return score, precision, recall, F1, gini, auc_pr, F1_macro, auc

gf_model_out_path = '/vast.mnt/home/20242222/thesis_spark/data/3_models/' + "aml-hi-small_model.pmml"
    
df = pd.read_parquet('/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_6GFP_HI-Small')  
df['IsLaundering'] = df['IsLaundering'].fillna(0)
df['IsLaundering'] = df['IsLaundering'].astype(int)
cols_remove = ['Timestamp_x','FromBank','FromAccount_x','ToBank',
               'ToAccount_x','PaymentFormat',
               'AmountReceived_USD_x','AmountPaid_USD','PaymentCurrency',
               'ReceivingCurrency','pattern','degree','index','Time',
               'FromAccount_y','ToAccount_y','Timestamp_y',
                 'AmountReceived_USD_y','IsLaundering']

cols_keep = [col for col in df.columns if col not in cols_remove]
X = df[cols_keep]
y = df['IsLaundering']
start_time = time.time()
X_train_gf, X_test_gf, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

params = {
    'boosting': 'gbdt',
    'metric': 'auc',
    'num_round': 185,
    'num_leaves': 21,
    'max_bin': 256,
    'learning_rate': 0.08995441299910924,
    'lambda_l1': 0.4902016501409548,
    'lambda_l2': 81.93169246795033,
    'scale_pos_weight': 4.495921090533586,
    'alpha': 0.8028096762102561,
    'gamma': 2.1902844884226473,
    'seed': 5935727,
    'max_depth': 10
}

print("----------------------------------------------------------------------------------")
score, precision, recall, F1, gini, auc_pr, F1_macro, auc = lgbm_train_evaluate(X_train_gf, y_train, X_test_gf, y_test, params, gf_model_out_path, gen_pmml=True)
duration = time.time() - start_time 
print("----------------------------------------------------------------------------------")
print("HI-small: \n")
print("F-Beta: ", score)
print("precision: ", precision)
print("recall: ", recall)
print("F1: ", F1)
print("F1 macro: ", F1_macro)
print("gini: ", gini)
print("auc_pr: ", auc_pr)
print('auc', auc)
print('time:', duration)


###############################
df = pd.read_parquet('/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_6GFP_LI-Small')  
df['IsLaundering'] = df['IsLaundering'].fillna(0)
df['IsLaundering'] = df['IsLaundering'].astype(int)

cols_remove = ['Timestamp_x','FromBank','FromAccount_x','ToBank',
               'ToAccount_x','PaymentFormat',
               'AmountReceived_USD_x','AmountPaid_USD','PaymentCurrency',
               'ReceivingCurrency','pattern','degree','index','Time',
               'FromAccount_y','ToAccount_y','Timestamp_y',
                 'AmountReceived_USD_y','IsLaundering']

cols_keep = [col for col in df.columns if col not in cols_remove]

X = df[cols_keep]
y = df['IsLaundering']
start_time = time.time()
X_train_gf, X_test_gf, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("----------------------------------------------------------------------------------")
score, precision, recall, F1, gini, auc_pr, F1_macro, auc = lgbm_train_evaluate(X_train_gf, y_train, X_test_gf, y_test, params, gf_model_out_path, gen_pmml=True)
duration = time.time() - start_time 
print("----------------------------------------------------------------------------------")
print("LI-small: \n")
print("F-Beta: ", score)
print("precision: ", precision)
print("recall: ", recall)
print("F1: ", F1)
print("F1 macro: ", F1_macro)
print("gini: ", gini)
print("auc_pr: ", auc_pr)
print('auc', auc)
print('time:', duration)
###############################


df = pd.read_parquet('/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_6GFP_HI-Medium')
df['IsLaundering'] = df['IsLaundering'].fillna(0)
df['IsLaundering'] = df['IsLaundering'].astype(int)

cols_remove = ['Timestamp_x','FromBank','FromAccount_x','ToBank',
               'ToAccount_x','PaymentFormat',
               'AmountReceived_USD_x','AmountPaid_USD','PaymentCurrency',
               'ReceivingCurrency','pattern','degree','index','Time',
               'FromAccount_y','ToAccount_y','Timestamp_y',
                 'AmountReceived_USD_y','IsLaundering']

cols_keep = [col for col in df.columns if col not in cols_remove]


X = df[cols_keep]
y = df['IsLaundering']
start_time = time.time()
X_train_gf, X_test_gf, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("----------------------------------------------------------------------------------")
score, precision, recall, F1, gini, auc_pr, F1_macro, auc = lgbm_train_evaluate(X_train_gf, y_train, X_test_gf, y_test, params, gf_model_out_path, gen_pmml=True)
duration = time.time() - start_time 
print("----------------------------------------------------------------------------------")
print("HI-Medium: \n")
print("F-Beta: ", score)
print("precision: ", precision)
print("recall: ", recall)
print("F1: ", F1)
print("F1 macro: ", F1_macro)
print("gini: ", gini)
print("auc_pr: ", auc_pr)
print('auc', auc)
print('time:', duration)

###############################


df = pd.read_parquet('/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_6GFP_LI-Medium')
df['IsLaundering'] = df['IsLaundering'].fillna(0)
df['IsLaundering'] = df['IsLaundering'].astype(int)

cols_remove = ['Timestamp_x','FromBank','FromAccount_x','ToBank',
               'ToAccount_x','PaymentFormat',
               'AmountReceived_USD_x','AmountPaid_USD','PaymentCurrency',
               'ReceivingCurrency','pattern','degree','index','Time',
               'FromAccount_y','ToAccount_y','Timestamp_y',
                 'AmountReceived_USD_y','IsLaundering']

cols_keep = [col for col in df.columns if col not in cols_remove]


X = df[cols_keep]
y = df['IsLaundering']
start_time = time.time()
X_train_gf, X_test_gf, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("----------------------------------------------------------------------------------")
score, precision, recall, F1, gini, auc_pr, F1_macro, auc = lgbm_train_evaluate(X_train_gf, y_train, X_test_gf, y_test, params, gf_model_out_path, gen_pmml=True)
duration = time.time() - start_time 
print("----------------------------------------------------------------------------------")
print("LI-Medium: \n")
print("F-Beta: ", score)
print("precision: ", precision)
print("recall: ", recall)
print("F1: ", F1)
print("F1 macro: ", F1_macro)
print("gini: ", gini)
print("auc_pr: ", auc_pr)
print('auc', auc)
print('time:', duration)

###############################


df_e = pd.read_parquet('/vast.mnt/home/20242222/thesis_spark/data/2_feature/2_6GFP_etherium')
df_e['IsLaundering'] = df_e['IsLaundering'].fillna(0)
df_e['IsLaundering'] = df_e['IsLaundering'].astype(int)

X = df_e[cols_keep]
y = df_e['IsLaundering']
start_time = time.time()
X_train_gf, X_test_gf, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
print("----------------------------------------------------------------------------------")
score, precision, recall, F1, gini, auc_pr, F1_macro, auc = lgbm_train_evaluate(X_train_gf, y_train, X_test_gf, y_test, params, gf_model_out_path, gen_pmml=True)
duration = time.time() - start_time 
print("----------------------------------------------------------------------------------")
print("Etherium: \n")
print("F-Beta: ", score)
print("precision: ", precision)
print("recall: ", recall)
print("F1: ", F1)
print("F1 macro: ", F1_macro)
print("gini: ", gini)
print("auc_pr: ", auc_pr)
print('auc', auc)
print('time:', duration)