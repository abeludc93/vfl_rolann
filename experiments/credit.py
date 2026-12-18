"""
#!/usr/bin/env python3
experiments/credit.py
~~~~~~~~~~~~~~~~~~~~~~~~
Experiment with the UCI ML - Default Credit Dataset.
+ Samples:  30000
+ Features: 23
+ Task:     binary classification
"""
#%% [0. SYSPATH]
# To avoid using relative imports (requires setting up modules)
# we update PYTHONPATH to include the root directory (cwd parent)
import sys
from pathlib import Path
import argparse

# pythonpath
if __file__ is None:    p = Path.cwd().parent
else:                   p = Path(__file__).parents[1]
sys.path.insert(0, str(p))

# cmd parser 
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--rnd_cols", type=int, default=0)
args = parser.parse_args([] if "ipykernel" in sys.modules else None)
SEED = args.seed
COLS = bool(args.rnd_cols)
print(f"SEED: {SEED} | COLS: {COLS}")

# %% [1. DATASET]
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from helpers import balance_train_data
import numpy as np
import pandas as pd

# Carga
default_of_credit_card_clients = fetch_ucirepo(id=350) 
X = default_of_credit_card_clients.data.features 
y = default_of_credit_card_clients.data.targets 
labels = np.unique(y)
print(f"Reparto clases [1|0]: {y.value_counts()}")

# Preprocesado
map_columns = {'X1': 'LIMIT_BAL',
               'X2': 'SEX',
               'X3': 'EDUCATION',
               'X4': 'MARRIAGE',
               'X5': 'AGE',
    
               'X6': 'PAY_0',
               'X7': 'PAY_2',
               'X8': 'PAY_3',
               'X9': 'PAY_4',
               'X10': 'PAY_5',
               'X11': 'PAY_6',

               'X12': 'BILL_AMT1',
               'X13': 'BILL_AMT2',
               'X14': 'BILL_AMT3',
               'X15': 'BILL_AMT4',
               'X16': 'BILL_AMT5',
               'X17': 'BILL_AMT6',
							
               'X18': 'PAY_AMT1',
               'X19': 'PAY_AMT2',
               'X20': 'PAY_AMT3',
               'X21': 'PAY_AMT4',
               'X22': 'PAY_AMT5',
               'X23': 'PAY_AMT6',
               }

X = X.rename(columns=map_columns)

num_demo_cols = ['LIMIT_BAL', 'AGE']
cat_demo_cols = ['SEX', 'EDUCATION', 'MARRIAGE']
pay_cols = [ # 18 variables
    'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
    'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
    'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6'] 

X['EDUCATION'] = X['EDUCATION'].replace({0: 4, 5: 4, 6: 4}) # Agrupamos 0, 5 y 6 en la categoría 4 (others)
X['MARRIAGE'] = X['MARRIAGE'].replace({0: 3})               # Agrupamos el 0 en la categoría 3 (others)

X_cat_demo = pd.get_dummies(X[cat_demo_cols], columns=cat_demo_cols, dtype=int)
X_final = pd.concat([X[pay_cols + num_demo_cols], X_cat_demo], axis=1)

# Info cols
np.random.seed(SEED)
if COLS:    X_final = X_final[np.random.permutation(X_final.columns)]
print("Cols: ", [f"{i+1}: {col}" for i,col in enumerate(X_final.columns)])

# División datos: 70-30 train-(val,test)
Xtrain, Xvaltest, ytrain, yvaltest = \
    train_test_split(X_final, y, test_size=0.3, stratify=y, random_state=SEED)

# División datos: 50-50 val-test
Xval, Xtest, yval, ytest = \
    train_test_split(Xvaltest, yvaltest, test_size=0.5, stratify=yvaltest, random_state=SEED)

# Centrado de datos (etiquetas)
Xtrainbal, ytrainbal = balance_train_data(Xtrain, ytrain, random_state=SEED)

# Normalización (datos entrada)
scaler = StandardScaler().set_output(transform='pandas')
scaler.fit(Xtrain)

Xtrain      = scaler.transform(Xtrain)
Xtrainbal   = scaler.transform(Xtrainbal)
Xval        = scaler.transform(Xval)
Xtest       = scaler.transform(Xtest)

# Numpy
X_train     = Xtrain.to_numpy()
X_train_bal = Xtrainbal.to_numpy()
X_val       = Xval.to_numpy()
X_test      = Xtest.to_numpy()
y_train     = ytrain.to_numpy()
y_train_bal = ytrainbal.to_numpy()
y_val       = yval.to_numpy()
y_test      = ytest.to_numpy()

#%% [DUMMY MODELS]
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score, accuracy_score

# 'prior':      returns the most frequent class label
# 'stratified': randomly samples vectors from a distribution of the prior probabilities
model = DummyClassifier(strategy='stratified', random_state=SEED)
model.fit(X_train, y_train)

# Metrics
score_train = model.predict_proba(X_train)
score_test  = model.predict_proba(X_test)
pred_train  = model.predict(X_train)
pred_test   = model.predict(X_test)

acc_train   = accuracy_score(y_train, pred_train)
acc_test    = accuracy_score(y_test, pred_test)
auc_train   = roc_auc_score(y_train, score_train[:, 1])
auc_test    = roc_auc_score(y_test, score_test[:, 1])

print(f"Accuracy train: {100 * acc_train:.2f} %")   # 77.88 %
print(f"Accuracy test: {100 * acc_test:.2f} %")     # 77.87 %
print(f"AUC train: {100 * auc_train:.2f} %")        # 50    %
print(f"AUC test: {100 * auc_test:.2f} %")          # 50    %

# %% [ESCENARIOS VFL]
from helpers import run_grid_search, run_grid_search_lr, check_lipschitz, compute_metric
from sklearn.metrics import roc_auc_score, accuracy_score

#%% (1a) - Split balanceado - BCD ROLANN
# BCD params
bcd_grid  = {
    #'p': [2, 4, 8, 12],                     # split
    #'mode_bcd': ['sequential', 'parallel'], # modes
    'p': [[18, 11], [4, 25]],
    'mode_bcd': ['parallel'],
    'lr': [1],                              # learning rate
    'tol': [0],                             # tol diff_Z
    'max_iter': [1000],                     
    'heur': [True]                          # parallel heuristic
}
rolann_grid = {
    'f_act': ['logs'],
    'lam': [.1],
    #'f_act': ['logs', 'tanhip'],
    #'lam': [.001, .1, 1, 100],
}

# Lanzamos experimento
exps = run_grid_search(X_train, y_train, X_val, y_val, rolann_grid|bcd_grid, mode='binary')

# Unimos dataframes de cada prueba con resultados extra
dfs = []
for mdl, vfl_mdl in exps:
    w_optim, f_act, lam = mdl[0].w_, mdl[0].f_act, mdl[0].lam
    df = vfl_mdl[0].get_results(name='bcd_bal')
    df = compute_metric(df, 'auc_test', roc_auc_score, X_test, y_test, label=False)
    dfs.append(df)
df_bcd = pd.concat(dfs)


#%% (1b) - Split balanceado - VFL LR
#lam_lr  = [.0001, 0.01, 1, 100]
#lr_bfgs = [.5, 1]                   # learning rates bfgs: medio paso y paso quasi-Newton entero
#lr_gd   = [float(np.round(f/check_lipschitz(X_train, max(lam_lr), clf=True), decimals=2))
#           for f in lr_bfgs]        # learning rates gd: inversa cte Lipschitz
lam_lr  = [.1]
lr_bfgs = [1]
lr_gd   = [float(np.round(1/check_lipschitz(X_train, max(lam_lr), clf=True), decimals=2))]

vfl_grid = {
    #'p':        [2, 4, 8, 12],      # split
    'p': [[18, 11], [4, 25]],
    'taylor':   [False],            # only if fhe is involved
}
lr_grid = {
    'lam':      lam_lr,             # l2 reg
    'tol':      [0],
    'max_iter': [1000],             # same as BCD
}
lrvfl_grid_gd   = lr_grid | vfl_grid | {'lr': lr_gd, 'method': ['gd']}
lrvfl_grid_bfgs = lr_grid | vfl_grid | {'lr': lr_bfgs, 'method': ['bfgs']}

# Lanzamos experimento
exps_lr  = run_grid_search_lr(X_train, y_train, X_val, y_val, lrvfl_grid_gd, mode='auto')
exps__lr = run_grid_search_lr(X_train, y_train, X_val, y_val, lrvfl_grid_bfgs, mode='auto')   
exps_lr.extend(exps__lr)

# Unimos dataframes con resultados extra
dfs = []
for mdl, vfl_mdl in exps_lr:
    df = vfl_mdl[0].get_results(name='lr_bal')
    df = compute_metric(df, 'auc_test', roc_auc_score, X_test, y_test, label=False)
    dfs.append(df)
df_lr = pd.concat(dfs).assign(time_setup=0)


#%% (1c) - Split balanceado - FedTree
from tqdm import tqdm
from sklearn.model_selection import ParameterGrid
from fedtree import FLClassifier
from sklearn.metrics import roc_auc_score, accuracy_score

ft_params = {'mode': 'vertical', 'partition_mode': 'vertical', 'privacy_tech': 'none', 'seed': SEED, 'verbose': 1}
ft_grid = {
    #'n_parties':        [2, 4, 8, 12],      # split
    #'max_depth':        [3, 6],
    #'n_trees':          [50, 100],
    #'learning_rate':    [.05, .1],
    'n_parties':        [[18, 11], [4, 25]],
    'max_depth':        [6],
    'n_trees':          [50],
    'learning_rate':    [.1],

    'max_num_bin':      [32],
    'lambda_ft':        [1],                # l2 reg
}

metrics = [(roc_auc_score, True, 'auc'), (accuracy_score, False, 'acc')]
dfs = []
for params in tqdm(ParameterGrid(ft_grid), desc='FedTree'):
    ft_mdl = FLClassifier(**ft_params)
    ft_mdl.set_params(**params)
    ft_mdl.fit(X_train, y_train)
    df = ft_mdl.get_results(name='ft_bal')
    #score_train = ft_mdl.get_scores(Xy=(X_train, y_train), scorer_lst=metrics, name='train')
    score_val   = ft_mdl.get_scores(Xy=(X_val,  y_val),  scorer_lst=metrics, name='val')
    score_test  = ft_mdl.get_scores(Xy=(X_test, y_test), scorer_lst=metrics, name='test')
    df = df.join(score_val).join(score_test)
    dfs.append(df)
df_ft = pd.concat(dfs)


#%% (1d) - Split balanceado - SplitNN
from tqdm import tqdm
from sklearn.model_selection import ParameterGrid
from splitnn import SplitNNClassifier
from sklearn.metrics import roc_auc_score, accuracy_score

nn_params = {'shuffle':True, 'device':'cpu', 'verbose':False, 'random_state':SEED, 'snapshot_frequency':3}
nn_grid = {
    # Arquitectura
    #'n_parties':            [2, 4, 8 ,12],          # split (int)
    #'n_parties': [[18, 11], [4, 25]],
    'n_parties': [2],

    #'hidden_dims_clients'|'hidden_dims_server'     # capas ocultas
    'activation':           ['relu'],               # 'relu'|'tanh'|'gelu'

    # Ites
    'epochs':               [50],                   # int
    'batch_size':           [256],                  # int

    # Early stop        
    'early_stopping':       [False],                # bool
    'validation_fraction':  [0.0],                  # float (if ↑ True)
    'patience':             [10],                   # int   (if ↑ True)
    'min_delta':            [0],                    # float (if ↑ True)

    # Optimizador       
    #'learning_rate':        [.001, .003],           # float
    'learning_rate': [.001],

    'optimizer':            ['adamw'],              # 'sgd'|'adam'|'adamw'
    'momentum':             [0.0],                  # float
    'weight_decay':         [1e-4],                 # float
    #'dropout':              [0, .2],                # float (0<=dropout<1)
    'dropout':              [0,]
}
nn_grids = [ # emparejamos cada red para no mezclar/cruzar arquitecturas diferentes
    nn_grid | {"hidden_dims_clients": [(16,)],      "hidden_dims_server": [(32,)]  },
    nn_grid | {"hidden_dims_clients": [(64, 16)],   "hidden_dims_server": [(64,32)]},
]

metrics = [(roc_auc_score, True, 'auc'), (accuracy_score, False, 'acc')]
dfs = []
for params in tqdm(ParameterGrid(nn_grids), desc='SplitNN'):
    nn_mdl = SplitNNClassifier(**nn_params)
    nn_mdl.set_params(**params)
    nn_mdl.fit(X_train, y_train)
    df = nn_mdl.get_results(name='nn_bal')
    #score_train = nn_mdl.get_scores(Xy=(X_train, y_train), scorer_lst=metrics, name='train')
    score_val   = nn_mdl.get_scores(Xy=(X_val,  y_val),  scorer_lst=metrics, name='val')
    score_test  = nn_mdl.get_scores(Xy=(X_test, y_test), scorer_lst=metrics, name='test')
    df = df.merge(score_val, on='iter').merge(score_test, on='iter')
    #df = df.join(score_val.iloc[:,:-1]).join(score_test.iloc[:,:-1])
    dfs.append(df)
df_nn = pd.concat(dfs)


#%%  Guardamos resultados
import pandas as pd

df_lm = pd.concat([df_bcd, df_lr]) # linear models
ruta_fichero = Path.cwd() / f"credit_{SEED}.pkl"
pd.to_pickle({"lm": df_lm, "fedtree": df_ft, "splitnn": df_nn}, ruta_fichero)

#%% ===================================================================================
"""
INFO Y TODOs:
+ En esta 1era versión, se guarda extensivamente la evolución de las métricas para todos
  los modelos en sus diferentes DataFrames. Una versión más ligera y normativa haría:
  
  1. Los "gridsearch" para afinar los hiperparams solo usando (X_val/y_val) y una métrica objetivo (auc).
  2. No necesitaría guardar los resultados intermedios ni su evolución, solo devolver los mejores params.
  3. Se tendría que normalizar de nuevo el conj. de datos (TRAIN|VAL), entrenar el mejor modelo de cada
     baseline sobre él y evaluar sobre TEST, guardando ahora sí la evolución de su comportamiento.

En los modelos que implementen la interfaz de sklearn.base.Estimator esto se puede hacer fácilmente
creando una pipeline:
    (StandarScaler|>Estimator|>GridSearchCV(cv=PredefinedSplit, refit=True, scoring='auc'))

En una futura versión se hará de esta manera. Tal y como está ahora tarda más pero
también se guardan más cantidad de resultados intermedios, que son buenos para una primera exploración
de resultados. La idea es así hacer un gridsearch, obtener mejor modelo y guardar solo un dataframe
con la evolución de resultados para cada mejor modelo de cada baseline.

Lo único "irregular" de este script es que no se re-entrena y normaliza de nuevo el dataset con (TRAIN|VAL).
"""