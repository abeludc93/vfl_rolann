#%% [SYSPATH]
from pathlib import Path
import sys

# PYTHONPATH 
if __file__ is None:    p = Path.cwd().parent
else:                   p = Path(__file__).parents[1]
sys.path.insert(0, str(p))

#%% [LEEMOS FICHERO]
import pandas as pd
SEED = 1
ruta_fichero = Path.cwd() / f"credit_{SEED}.pkl"
df_mdls = pd.read_pickle(ruta_fichero)
df_lm, df_ft, df_nn = df_mdls['lm'], df_mdls['fedtree'], df_mdls['splitnn']

#%% [EXPLORACION RESULTADOS]
from plotters import plot_sns, plot_weights_comparison
sns_params = {
    'x': 'iter',        # Eje X
    'y': 'diff_Z',      # Eje Y
    'hue': 'lr',        # Distinto color para cada Learning Rate
    'style': 'mode',    # Distinto trazo (sólido, punteado) para SEQ vs PAR
    'size': 'p',        # Distinto tamaño
    'linewidth': 1.5,   # etc
    'palette': 'bright',
}

#%% [1. EVOLUCION METRICAS]
plot_sns(df_bcd.query("iter<40"), plot_log=True, **sns_params|{'y': 'diff_w', 'hue':'mode', 'style':'lr'})
plot_sns(df_all, plot_log=False, **sns_params|{'y': 'auc_train', 'hue': 'name', 'style': 'lr'})
plot_sns(df_all, plot_log=True, **sns_params|{'y': 'diff_w', 'hue': 'name', 'style': 'lr'})
bcd_p4_w = exps[1][0][0].w_
bcd_p2_w = exps[0][0][0].w_
plot_weights_comparison(bcd_p2_w, bcd_p4_w, 'P2', 'P4', 'BCD')
plot_weights_comparison(bcd_p2_w, exps[0][1][0].w_, 'CENT', 'BCDP2')
plot_weights_comparison(bcd_p2_w, exps[1][1][0].w_, 'CENT', 'BCDP4')
lr_p2_w=exps_lr[0][0][0].w_
lr_p4_w=exps_lr[1][0][0].w_
plot_weights_comparison(lr_p2_w, lr_p4_w, 'P2', 'P4', 'LR')
plot_weights_comparison(lr_p2_w, exps[0][1][0].w_, 'CENT', 'VFLP2', 'LR')
plot_weights_comparison(lr_p2_w, exps[1][1][0].w_, 'CENT', 'VFLP4', 'LR')
plot_sns(df_ft, plot_log=False, **sns_params|{'y': 'acc_train', 'size': 'n_parties', 'hue': 'learning_rate', 'style':None})