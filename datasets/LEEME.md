# DATASETS

Los conjuntos de datos de esta carpeta se dividen por 1) tipo de tarea, y 2) referencias donde han sido usados.

La primera división separa datasets de clasificación frente a regresión.

La segunda división organiza los datasets según los artículos de VFL donde se emplean y que nos sirven para una futura comparación de resultados. Especificamente estas referencias  son:

1. `/FedHEONN`: selección de datasets usados en el paper de FedHEONN (*MiniBoone, DryBean y Skin*).
2. `/FedBCD`: selección de datasets usados en el paper de FedBCD (*DefaultCredit*).
3. `/VFL_Review`: selección de datasets listados en el compedio de la review VFL_Review_algorithms (*Income, Bank, CreditCard, Breast, Diabetes*).

Se descartan datasets no tabulares (imágenes, texto, señales) y masivos (*SUSY/HEPMASS*).

Los primeras pruebas se realizarán con los datasets incluidos bajo `clasificacion/FedHEONN` con el próposito de obtener resultados semejantes a FedHEONN en el entorno VFL. Cabe mencionar que en el paper de FedHEONN la regularización se fija en ($\lambda=1\times10^{-3}$), ya que en él se realiza un estudio del comportamiento ante diferente número de clientes, y no se busca maximizar la métrica resultado.

## DESCARGA Y CARGA DE DATOS

Todos los datasets que disponibles en el `UCI Machine Learning Repository` se descargarán de ahí y se guardan con formato `xslx` en un único fichero (con dos hojas, `X` e `y`). Se ha dispuesto un script `download.py` a tal efecto.

Los datasets no disponibles en el repositorio se desglosan en el apartado de abajo con sus referencias originales para su descarga manual. Si se encuentran dividios en fichero separados de entrenamiento y test se se juntarán en un único fichero `xlsx` con dos hojas `X` e `y` para adaptarse al formato anterior. Con ello se busca que el proceso de carga sea el mismo para todos.

## FUENTES DATASETS

**FedHEONN**:
| Dataset | Muestras | Variables | Clases/Salidas | Tarea |
| ------- | -------- | --------- | -------------- | ----- |
| [Miniboone](https://archive.ics.uci.edu/dataset/199/miniboone+particle+identification) | 130064 | 50 | 2 | Clasificación |
| [Drybean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) | 13611 | 16 | 7 | Clasificación |
| [Skin](https://archive.ics.uci.edu/dataset/229/skin+segmentation) | 245057 | 3 | 2 | Clasificación |

**LANNSVD**:
| Dataset | Muestras | Variables | Clases/Salidas | Tarea |
| ------- | -------- | --------- | -------------- | ----- |
| [Magic](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope) | 19020 | 10 | 2 | Clasificación |
| [MNIST*](http://yann.lecun.com/exdb/mnist/) | 60000 | 784 | 10 | Clasificación |
| [Bright*](https://ieeexplore.ieee.org/document/8024167) | 2462 | 14 | 2 | Clasificación |
| [Brain](https://ieeexplore.ieee.org/document/8024167) | 21 | 12625 | 2 | Clasificación |
| [Leukemia*](https://ieeexplore.ieee.org/document/8024167) | 38 | 7129 | 2 | Clasificación |
| [CNS*](https://ieeexplore.ieee.org/document/8024167) | 60 | 7129 | 2 | Clasificación |
| [Colon*](https://ieeexplore.ieee.org/document/8024167) | 62 | 2000 | 2 | Clasificación |
| [Lung*](https://ieeexplore.ieee.org/document/8024167) | 181 | 12533 | 2 | Clasificación |
| [Prostate*](https://ieeexplore.ieee.org/document/8024167) | 136 | 12600 | 2 | Clasificación |
| [Ovarian](https://ieeexplore.ieee.org/document/8024167) | 253 | 15154 | 2 | Clasificación |
| [ALLAML*](https://ruc.udc.es/entities/publication/dd33865f-6421-4afe-838e-b5ad6ebac06a) | 72 | 7129 | 2 | Clasificación |


**FedBCD**:
| Dataset | Muestras | Variables | Clases/Salidas | Tarea |
| ------- | -------- | --------- | -------------- | ----- |
| [DefaultCreditCard](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | 30000 | 23 | 2 | Clasificación |

**VFL Review**:
| Dataset | Muestras | Variables | Clases/Salidas | Tarea |
| ------- | -------- | --------- | -------------- | ----- |
| [Adult](https://archive.ics.uci.edu/dataset/2/adult) | 48842 | 14 | 2 | Clasificación |
| [Bank](https://archive.ics.uci.edu/dataset/222/bank+marketing) | 45211 | 16 | 2 | Clasificación |
| [Breast](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) | 569 | 30 | 2 | Clasificación |

**VertiBench**:
| Dataset | Muestras | Variables | Clases/Salidas | Tarea |
| ------- | -------- | --------- | -------------- | ----- |
| [MSD](https://archive.ics.uci.edu/dataset/203/yearpredictionmsd) | 515345 | 90 | 1 | Regresión |
| [Covertype](https://archive.ics.uci.edu/dataset/203/yearpredictionmsd) | 581012 | 54 | 7 | Clasificación |
| [Letter](https://archive.ics.uci.edu/dataset/59/letter+recognition) | 20000 | 16 | 26 | Clasificación |
| [Gisette*](https://archive.ics.uci.edu/dataset/203/yearpredictionmsd) | 13500 | 5000 | 2 | Clasificación |

**Label Leakage**:
| Dataset | Muestras | Variables | Clases/Salidas | Tarea |
| ------- | -------- | --------- | -------------- | ----- |
| [CaliforniaHousing](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html) | 20640 | 8 | 1 | Regresión |


**FedOnce**:
| Dataset | Muestras | Variables | Clases/Salidas | Tarea |
| ------- | -------- | --------- | -------------- | ----- |
| [Superconduct](https://archive.ics.uci.edu/dataset/464/superconductivty+data) | 21263 | 81 | 1 | Regresión |
| [Gisette](https://archive.ics.uci.edu/dataset/170/gisette) | 13500 | 5000 | 2 | Clasificación |


Nota: los datasets marcados con asterisco (*) vienen divididos en conjuntos de entrenamiento y test.

**Carga de datos**: usar la función `helpers/load_dataset(path)` indicando la ruta del conjunto de datos.

----

<font color='red'>NOTA:</font> de los datasets (*Leukemia, Colon, CNS y Bright*) solo están disponibles los conjuntos de entrenamiento. No se han encontrado los conjuntos de **test** correspondientes.