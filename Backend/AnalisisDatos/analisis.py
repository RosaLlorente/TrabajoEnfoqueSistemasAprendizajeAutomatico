# ============================================================
# ANÁLISIS EXPLORATORIO DE DATOS (EDA) - RECOMENDADOR DE CURSOS
# ============================================================
# Este script realiza un análisis exploratorio del dataset de usuarios con el objetivo de:
#
# 1. Comprender la estructura general de los datos disponibles
# 2. Identificar tipos de variables y posibles valores nulos
# 3. Obtener estadísticas descriptivas de las variables numéricas
# 4. Analizar la distribución de variables categóricas clave
# 5. Explorar variables complejas como listas (intereses) y diccionarios (cursos)
# 6. Detectar patrones iniciales y relaciones entre variables
#
# Este análisis permite entender el comportamiento de los usuarios
# antes de aplicar técnicas de machine learning o clustering.
# ============================================================

#IMPORTACIÓN DE BIBLIOTECAS
from pathlib import Path

import pandas as pd

# RUTAS
BASE_DIR = Path(__file__).resolve().parents[1]
ruta_datos = BASE_DIR / "ModeloAI" / "datos.json"

#DECLARACIÓN DE FUNCIONES
def analisis_datos():
    """
    Realiza un análisis exploratorio básico del dataset:
    - estructura general
    - estadísticas descriptivas
    - distribución de variables categóricas
    """

    df = pd.read_json(ruta_datos)

    print("\n==============================")
    print(" ANÁLISIS EXPLORATORIO (EDA)")
    print("==============================")

    print("\n INFO GENERAL")
    print(df.info())

    print("\n DESCRIPCIÓN NUMÉRICA")
    print(df.describe())

    print("\n DISTRIBUCIÓN DE NIVELES")
    print(df["nivel"].value_counts())

    print("\n DISTRIBUCIÓN DE ESTUDIOS")
    print(df["estudios"].value_counts())
    
    print("\n DISTRIBUCIÓN DE HORAS DE ESTUDIO")
    print(df["horas_estudio"].describe())

    print("\n INTERESES MÁS FRECUENTES")
    print(df["intereses"].explode().value_counts())

    print("\n PROMEDIO DE CURSOS")
    print(df["cursos"].apply(pd.Series).mean())

    print("\n USUARIO MÁS ACTIVO")
    print(df.loc[df["horas_estudio"].idxmax()])

    print("\n CORRELACIÓN ENTRE VARIABLES NUMÉRICAS")
    print(df.select_dtypes(include="number").corr())


# EJECUCIÓN
analisis_datos()