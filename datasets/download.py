#!/usr/bin/env python3
"""
datasets/download.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Script para descargar aquellos datasets alojados en el repositorio UCIML.
"""
import pandas as pd
from ucimlrepo import fetch_ucirepo

DS = {'Skin': 229,
      'DryBean': 602,
      'DefaultCreditCard': 350,
      'Breast': 17,
      'Bank': 222,
      'Adult': 2,
      'Magic': 159,
      'Superconduct': 464}

def download_save(dic_ds):
	for key, value in dic_ds.items():
		print(f"Descargando {key} ({value})...")
		dataset = fetch_ucirepo(id=value)
		X, y = dataset.data.features, dataset.data.targets
		with pd.ExcelWriter(f"{key}.xlsx") as writer:
			X.to_excel(writer, sheet_name="X", index=False)
			y.to_excel(writer, sheet_name="y", index=False)
		print("Listo")

def transform_csv(path, fout):
    df = pd.read_csv(path, header=None)
    print(f"CSV leído correctamente: {df.shape}")
    df_X = df.copy().iloc[:,:-1]
    df_y = df.copy().iloc[:,-1].to_frame()
    df_X.columns = [f"Feat {i+1}" for i in df_X.columns]
    df_y.columns = ["Class"]
    with pd.ExcelWriter(fout) as writer:
        df_X.to_excel(writer, sheet_name="X", index=False)
        df_y.to_excel(writer, sheet_name="y", index=False)
    print("Listo!")

if __name__ == '__main__':
    download_save(DS)
