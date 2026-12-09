# %% 1. Preparar el entorno interactivo
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

# En Jupyter, abre la raíz del repo o la carpeta experiments.
base = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
repo = base if (base / "plotters.py").exists() else base.parent
sys.path.insert(0, str(repo))
from plotters import plot_sns


# %% 2. Elegir los ficheros que entran en la comparación
carpeta = repo / "experiments"   # Cambia esta ruta si los .pkl están en otra carpeta.
semillas = [1]                   # Usa [1, 2, 3] para el resumen de las tres ejecuciones.
ficheros = [carpeta / f"credit_{s}.pkl" for s in semillas]
display(ficheros)


# %% 3. Cargar los historiales. Cada fila es una observación durante el entrenamiento.
partes = []
for seed, fichero in zip(semillas, ficheros):
    datos = pd.read_pickle(fichero)
    for clave in ["lm", "fedtree", "splitnn"]:
        partes.append(datos[clave].assign(seed=seed))

historial = pd.concat(partes, ignore_index=True)
display(historial.groupby(["seed", "name"]).size().rename("filas"))


# %% 4. Poner nombre a las familias y unificar el coste en MB decimales
nombres = {"bcd_bal": "BCD-ROLANN", "lr_bal": "VFL-LR",
           "ft_bal": "FedTree", "nn_bal": "SplitNN"}
historial["familia"] = historial["name"].map(nombres)
historial["MB"] = historial["comm_cost"].astype(float)
en_bytes = historial["familia"].isin(["FedTree", "SplitNN"])
historial.loc[en_bytes, "MB"] /= 1e6


# %% 5. Identificar dónde empieza cada nuevo entrenamiento
# Los pickle guardan las trayectorias consecutivas. Al cambiar de configuración
# vuelve a empezar el contador de iteraciones, incluso si la primera iteración no es 1.
bloque = ["seed", "familia"]
inicio = historial.groupby(bloque)["iter"].diff().le(0)
historial["run"] = inicio.groupby([historial[c] for c in bloque]).cumsum()
id_run = ["seed", "familia", "run"]
display(historial.groupby(bloque)["run"].nunique().rename("configuraciones"))


# %% 6. Conservar la última fila de cada configuración y recuperar su lr inicial
# En BCD paralelo la heurística puede cambiar el paso durante la trayectoria.
historial["lr_inicial"] = historial.groupby(id_run)["lr"].transform("first")
finales = historial.groupby(id_run, sort=False).tail(1).copy().reset_index(drop=True)
display(finales[id_run + ["p", "iter", "lr_inicial", "lr", "auc_val"]].head(8))


# %% 7. Inspección rápida: la fila ganadora por familia y p de una sola semilla
una_semilla = finales.loc[finales["seed"] == semillas[0]]
filas = una_semilla.groupby(["familia", "p"])["auc_val"].idxmax()
mejores_una_semilla = una_semilla.loc[filas]
display(mejores_una_semilla[["familia", "p", "run", "mode", "lr_inicial", "lam",
                            "max_depth", "hidden_dims", "auc_val", "auc_test"]])
# idxmax elige la primera fila en un empate. Más abajo explicitamos el desempate.


# %% 8. Emparejar los dos pasos de GD entre semillas
# Credit calcula los pasos de GD como 0.5/L y 1/L y luego redondea.
# Guardamos esa etiqueta para comparar la misma regla aunque cambie el valor de L.
finales["paso"] = finales["lr_inicial"].astype(float).astype(str)
es_gd = (finales["familia"] == "VFL-LR") & (finales["mode"] == "gd")
for seed in semillas:
    mask = es_gd & (finales["seed"] == seed)
    pasos = sorted(finales.loc[mask, "lr_inicial"].unique())
    if len(pasos) == 2:  # Rejilla completa de Credit v1
        finales.loc[mask, "paso"] = finales.loc[mask, "lr_inicial"].map(dict(zip(pasos, ["0.5/L", "1/L"])))
    # En el pickle de prueba del repositorio hay un único paso fijo: conservamos su valor.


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


# %% 10. Promediar la última observación de la misma configuración entre semillas
resumen = finales.groupby(clave, as_index=False).agg(
    n=("auc_val", "count"), auc_val=("auc_val", "mean"), sd_val=("auc_val", "std"),
    auc_test=("auc_test", "mean"), sd_test=("auc_test", "std"),
    acc_val=("acc_val", "mean"), segundos=("total_time", "mean"), MB=("MB", "mean"),
)
assert resumen["n"].eq(len(semillas)).all(), "Hay configuraciones sin validar en todas las semillas"
# Con una única semilla, la desviación estándar muestral queda en NaN.
display(resumen.head())


# %% 11. Tabla principal: un ganador por familia
# Selección por VAL. En empate exacto elegimos menos MB, luego menor p y orden por config.
ranking = resumen.sort_values(["auc_val", "MB", "p", "config"], ascending=[False, True, True, True])
mejores = ranking.drop_duplicates("familia")
display(mejores.round(4))


# %% 12. Tabla por escenario: un ganador por familia para cada p
mejores_por_p = ranking.drop_duplicates(["familia", "p"])
tabla_por_p = mejores_por_p.pivot(index="familia", columns="p", values="auc_test")
display(tabla_por_p.round(4))


# %% 13. Explorar los empates de BCD: ver todos los parámetros a la misma AUC final
bcd = resumen.loc[resumen["familia"] == "BCD-ROLANN"]
empatados = bcd.loc[bcd["auc_val"] == bcd["auc_val"].max()]
display(empatados.sort_values(["p", "config"])[["p", "config", "auc_val", "segundos", "MB"]])


# %% 14. Eficacia: cómo cambia el resultado de test con el número de participantes
fig, ax = plt.subplots(figsize=(8, 4))
plot_sns(mejores_por_p, x="p", y="auc_test", hue="familia", marker="o",
         plot_log=False, ax=ax, title="Ganadores por validación para cada p")
ax.set_xticks(sorted(mejores_por_p["p"].unique()))
ax.set_ylabel("ROC-AUC de test")
plt.show()


# %% 15. Recuperar la trayectoria entera de los ganadores globales
# Guardamos seed y run para poder volver exactamente a los pesos w_i de esa ejecución.
runs_elegidos = finales.merge(mejores[clave], on=clave, validate="many_to_one")
curvas = historial.merge(runs_elegidos[id_run], on=id_run, validate="many_to_one")
display(runs_elegidos[id_run + ["p", "iter", "auc_val", "auc_test"]])


# %% 16. Eficiencia: evolución de AUC frente a comunicación acumulada
fig, ax = plt.subplots(figsize=(8, 4))
plot_sns(curvas, x="MB", y="auc_val", hue="familia", units="seed", estimator=None,
         plot_log=False, ax=ax, title="Ganadores globales · una curva por semilla")
ax.set_xscale("log")
ax.set_xlabel("Comunicación acumulada (MB)")
plt.show()


# %% 17. Eficiencia: evolución de AUC frente a tiempo acumulado
# FedTree repite el tiempo final en cada fila. Su coste final aparece en la tabla principal.
curvas_tiempo = curvas.loc[curvas["familia"] != "FedTree"]
fig, ax = plt.subplots(figsize=(8, 4))
plot_sns(curvas_tiempo, x="total_time", y="auc_val", hue="familia", units="seed",
         estimator=None, plot_log=False, ax=ax, title="Ganadores con tiempos intermedios")
ax.set_xscale("log")
ax.set_xlabel("Tiempo acumulado (s)")
plt.show()


# %% 18. Convergencia: distancia al óptimo centralizado de cada modelo lineal
lineales = curvas.loc[curvas["familia"].isin(["BCD-ROLANN", "VFL-LR"])].copy()
lineales["diff_w_optim"] = pd.to_numeric(lineales["diff_w_optim"])
fig, ax = plt.subplots(figsize=(8, 4))
plot_sns(lineales.loc[lineales["diff_w_optim"] > 0], x="iter", y="diff_w_optim",
         hue="familia", units="seed", estimator=None, ax=ax, title="Distancia al óptimo")
plt.show()


# %% 19. Convergencia BCD: variar solo p y mantener fija la configuración
# Edita esta celda para explorar modo, activación, lambda o seed.
seed_ejemplo = semillas[0]
config_bcd = mejores.loc[mejores["familia"] == "BCD-ROLANN", "config"].iloc[0]
runs_bcd = finales.query("config == @config_bcd and familia == 'BCD-ROLANN' and seed == @seed_ejemplo")
bcd_comparable = historial.merge(runs_bcd[id_run], on=id_run, validate="many_to_one")
bcd_comparable["diff_Z"] = pd.to_numeric(bcd_comparable["diff_Z"])
fig, ax = plt.subplots(figsize=(8, 4))
plot_sns(bcd_comparable.loc[bcd_comparable["diff_Z"] > 0], x="iter", y="diff_Z",
         hue="p", palette="tab10", ax=ax, title="BCD · misma configuración para todos los p")
plt.show()

# %%
