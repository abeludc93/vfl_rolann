"""
#!/usr/bin/env python3
experiments/credit.py
~~~~~~~~~~~~~~~~~~~~~~~~
Experiment with the UCI ML - Default Credit Dataset.
+ Samples:  30000
+ Features: 23
+ Task:     binary classification
"""
#%% [SYSPATH]
from pathlib import Path
import sys

# PYTHONPATH 
if __file__ is None:    p = Path.cwd().parent
else:                   p = Path(__file__).parents[1]
sys.path.insert(0, str(p))

#%% [LEEMOS FICHEROS]
import pandas as pd

# Ejecuciones
seeds = [1, 2, 3]
carpeta = Path.cwd().parent / "results"
ficheros = [carpeta / f"credit_{s}.pkl" for s in seeds]
print("Ficheros:", *ficheros, sep='\n')

# Concatenamos distintos modelos
df_mdls = []
for seed, fichero in zip(seeds, ficheros):
    dfs = pd.read_pickle(fichero)
    for key in ["lm", "fedtree", "splitnn"]:
        df = dfs[key].assign(seed=seed)
        # TODO: hasta corregir credit.py
        if key in "fedtree":    df["mode"] = "gbdt"
        if key in "splitnn":    df = df.assign(mode=df.method).drop('method', axis=1)
        df_mdls.append(df)

historial = pd.concat(df_mdls, ignore_index=True)

# Desglosamos nombres
nombres = {"bcd_bal": "BCD-ROLANN", "lr_bal": "VFL-LR", "ft_bal": "FedTree", "nn_bal": "SplitNN"}
historial["name"] = historial["name"].map(nombres)

# Corregimos costes_comm (MB)
historial["comm_cost"] = historial["comm_cost"].astype(float)
en_bytes = historial["name"].isin(["FedTree", "SplitNN"])
historial.loc[en_bytes, "comm_cost"] /= 1e6


#%% 1) [Filas y nº de configuraciones]
bloque_groupby = [historial["seed"], historial["name"]]
ini = historial.groupby(bloque_groupby)["iter"].diff() <= 0             # mask reset iters
historial["run"] = ini.groupby(bloque_groupby).cumsum()                 # runs w/ diff params

# Filas (iters) por modelo, configs y desglose de LM
display(historial.groupby(bloque_groupby).size().rename("filas"))
display(historial.groupby(bloque_groupby)["run"].nunique().rename("configuraciones"))
display(historial.groupby(["seed","name","mode"])["run"].nunique().rename("configuraciones-mode"))

#%% 2) Extraemos estado final de cada ejecución (run) y mejor AUC_VAL
bloque_run = ["seed", "name", "run"]
historial["lr_inicial"] = historial.groupby(bloque_run)["lr"].transform("first")
finales = historial.groupby(bloque_run, sort=False).tail(1).copy().reset_index(drop=True)

# Estado final de cada ejecución
final_run = (finales[bloque_run + ["p", "iter", "lr_inicial", "lr", "mode", "f_act", "lam", "auc_val" ,"total_time", "comm_cost"]]
             .sort_values(["seed", "p"])
             .reset_index())
display(final_run)

# Mejor AUC_VAL final por modelo
resumen = (final_run
           .groupby(["name", "p", "mode"])
           .agg(auc_val_mean=("auc_val", "mean"),
                auc_val_std=("auc_val", "std"),
                total_time_mean=("total_time", "mean"),
                total_time_std=("total_time", "std"),
                comm_cost_mean=("comm_cost", "mean"),
                comm_cost_std=("comm_cost", "std"),)
           .reset_index()
           )
idx = resumen.groupby(["name", "p"])["auc_val_mean"].idxmax()
mejores = resumen.loc[idx].reset_index(drop=True)
display(mejores.sort_values(['p', 'auc_val_mean']).round(4))

#%% ==== SEGUIR -> Por ejemplo, mejores modelos por SEED = 1 y P = 4
seed_sel = 1
p_sel = 4

#%%
# Modos ganadores según AUC_VAL medio
ganadores = mejores.query("p == @p_sel")

# Recuperamos la mejor ejecución de cada modelo para esa seed
seleccion = []

for _, row in ganadores.iterrows():

    aux = finales[
        (finales["seed"] == seed_sel) &
        (finales["name"] == row["name"]) &
        (finales["p"] == p_sel) &
        (finales["mode"] == row["mode"])
    ]

    if not aux.empty:
        seleccion.append(aux.loc[aux["auc_val"].idxmax()])

seleccion = pd.DataFrame(seleccion).reset_index(drop=True)

display(seleccion[["seed", "name", "p", "run", "mode", "auc_val"]])

hist_sel = []

for _, row in seleccion.iterrows():

    aux = historial[
        (historial["seed"] == row["seed"]) &
        (historial["name"] == row["name"]) &
        (historial["p"] == row["p"]) &
        (historial["run"] == row["run"])
    ].copy()

    hist_sel.append(aux)

hist_sel = pd.concat(hist_sel, ignore_index=True)



# %% 3) AUC_VAL vs tiempo
import seaborn as sns
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 5))
sns.lineplot(data=hist_sel, x="total_time", y="auc_val", hue="name", ax=ax)
ax.set_xlabel("Tiempo ejecución (s)")
ax.set_ylabel("AUC_VAL")
ax.set_title(f"AUC_VAL vs tiempo (seed={seed_sel}, p={p_sel})")
ax.set_xscale('log')
ax.grid(alpha=0.5)
ax.axvline(hist_sel.query("name == 'FedTree'").total_time.iloc[-1],
           label='FedTree*', color='orange', linestyle='dashed')
plt.tight_layout()
plt.show()

#%% 4) AUC_VAL vs comunicación
import seaborn as sns
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 5))
sns.lineplot(data=hist_sel, x="comm_cost", y="auc_val", hue="name", ax=ax)
ax.set_xlabel("Costes comunicación (MB)")
ax.set_ylabel("AUC_VAL")
ax.set_title(f"AUC_VAL vs COMM (seed={seed_sel}, p={p_sel})")
ax.set_xscale('log')
ax.grid(alpha=0.5)
plt.tight_layout()
plt.show()

#%% 5) AUC_VAL vs iters
import seaborn as sns
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 5))
sns.lineplot(data=hist_sel, x="iter", y="auc_val", hue="name", ax=ax)
ax.set_xlabel("Iteraciones")
ax.set_ylabel("AUC_VAL")
ax.set_title(f"AUC_VAL vs ITERS (seed={seed_sel}, p={p_sel})")
ax.set_xscale('log')
ax.grid(alpha=0.5)
plt.tight_layout()
plt.show()

#%% 6) CONVERGENCIA LM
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

plot_sns(hist_sel.query("name in ['BCD-ROLANN', 'VFL-LR']"),
         plot_log=True,
         title=f"(seed={seed_sel}, p={p_sel})",
         **sns_params|{'y':'diff_w_optim', 'hue':'name', 'size': 'lr', 'style': None})

plot_sns(hist_sel.query("name in ['BCD-ROLANN', 'VFL-LR'] and iter < 200"),
         plot_log=True,
         title=f"(seed={seed_sel}, p={p_sel})",
         **sns_params|{'y':'diff_w_optim', 'hue':'name', 'size': 'lr', 'style': None})

#%% 7) AUC_TEST TODOS LOS MODELOS
plot_sns(hist_sel.query('iter < 200'),
         plot_log=False,
         title=f"(seed={seed_sel}, p={p_sel})",
         **sns_params|{'y':'auc_test', 'hue':'name', 'size': 'lr', 'style': None})


#%%================================================================================
#%%================================================================================
#%%================================================================================
#%%================================================================================
#%%================================================================================
#%%================================================================================

#%% 3) Emparejamos los dos pasos de GD con [0.5/L y 1/L]
finales["paso"] = finales["lr_inicial"].astype(float).astype(str)
es_gd = (finales["name"] == "VFL-LR") & (finales["mode"] == "gd")
for seed in seeds:
    mask = es_gd & (finales["seed"] == seed)
    pasos = sorted(finales.loc[mask, "lr_inicial"].unique())
    if len(pasos) == 2:
        finales.loc[mask, "paso"] = finales.loc[mask, "lr_inicial"].map(dict(zip(pasos, ["0.5", "1.0"])))

#%% 4) Juntamos hiperparams de cada modelo
# %% 9. Identificar cada configuración por sus hiperparámetros
# p está en su propia columna. Conservamos las columnas originales para consultas.
parametros = {
    "BCD-ROLANN": ["mode", "f_act", "lam", "paso", "init", "heur", "tol", "max_iter"],
    "VFL-LR": ["mode", "f_act", "lam", "paso", "init", "taylor", "tol", "max_iter"],
    "FedTree": ["max_depth", "n_trees", "paso", "lam", "max_num_bin"],
    "SplitNN": ["hidden_dims", "method", "paso", "dropout", "batch_size", "epochs",
                "activation", "weight_decay", "momentum", "early_stopping",
                "patience", "min_delta", "validation_fraction"],
}
for familia, columnas in parametros.items():
    mask = finales["familia"] == familia
    etiquetas = []
    for valores in finales.loc[mask, columnas].itertuples(index=False, name=None):
        etiquetas.append(", ".join(f"{c}={v}" for c, v in zip(columnas, valores)))
    finales.loc[mask, "config"] = etiquetas

clave = ["familia", "p", "config"]
assert not finales.duplicated(clave + ["seed"]).any(), "Revisa las columnas de hiperparámetros"
display(finales.loc[finales["familia"] == "FedTree", clave + ["auc_val"]].head())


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

#%% [1. MEJOR MODELO POR FAMILIA]

#df_bcd.groupby()


#%% [2. EVOLUCION METRICAS]

plot_sns(df_bcd.query('p == 12 and mode == "sequential" and iter < 20'),
         plot_log=False,
         title=f"p=, mode='sequential'",
         **sns_params|{'y': 'auc_test', 'hue': 'f_act', 'size': 'lam'})


#%% Evolución comparando f_act y l2reg
for p_iter in [2,4,8,12]:
    plot_sns(df_bcd.query('p == @p_iter and mode == "sequential" and iter < 100'),
             plot_log=True,
             title=f"p={p_iter}, mode='sequential'",
             **sns_params|{'y': 'diff_w', 'hue': 'f_act', 'size': 'lam'})



#%%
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