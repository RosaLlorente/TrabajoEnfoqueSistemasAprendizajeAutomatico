# ============================================================
# ANÁLISIS VISUAL DE DATOS - SISTEMA RECOMENDADOR DE CURSOS
# ============================================================
# Este módulo realiza un análisis visual exploratorio (EDA)
# del dataset de usuarios con el objetivo de:
#
# 1. Analizar la distribución de variables categóricas
#    (nivel, estudios, intereses)
# 2. Analizar variables numéricas (horas de estudio, cursos)
# 3. Detectar patrones de comportamiento en los usuarios
# 4. Complementar el preprocesamiento y el modelo de clustering
#
# Las visualizaciones permiten comprender mejor la estructura
# del dataset antes de aplicar técnicas de machine learning.
# ============================================================


# IMPORTACIÓN DE BIBLIOTECAS
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# CONFIGURACIÓN DE RUTAS
BASE_DIR = Path(__file__).resolve().parents[1]

ruta_datos = BASE_DIR / "ModeloAI" / "datos.json"


# CARGA DE DATOS
def cargar_datos():
    """
    Carga el dataset de usuarios desde un archivo JSON.

    Returns:
        pd.DataFrame: dataset cargado en memoria
    """
    return pd.read_json(ruta_datos)


# GRÁFICO: DISTRIBUCIÓN DE NIVELES
def grafico_niveles(df):
    """
    Representa la distribución de usuarios por nivel educativo.

    Args:
        df (pd.DataFrame): dataset de usuarios
    """
    plt.figure()
    df["nivel"].value_counts().plot(kind="bar")

    plt.title("Distribución de niveles de los usuarios")
    plt.xlabel("Nivel")
    plt.ylabel("Número de usuarios")

    plt.tight_layout()
    plt.show()


# GRÁFICO: DISTRIBUCIÓN DE ESTUDIOS
def grafico_estudios(df):
    """
    Muestra la distribución de los niveles de estudios
    de los usuarios del sistema.

    Args:
        df (pd.DataFrame): dataset de usuarios
    """
    plt.figure()
    df["estudios"].value_counts().plot(kind="bar")

    plt.title("Distribución de estudios")
    plt.xlabel("Estudios")
    plt.ylabel("Número de usuarios")

    plt.tight_layout()
    plt.show()


# GRÁFICO: MEDIA DE NIVEL POR CURSO
def grafico_promedio_nivel_cursos(df):
    """
    Calcula y representa el nivel medio de cada curso.

    Permite identificar qué cursos están más dominados
    o mejor valorados por los usuarios.

    Args:
        df (pd.DataFrame): dataset de usuarios
    """
    cursos = df["cursos"].apply(pd.Series)

    plt.figure()
    cursos.mean().sort_values().plot(kind="bar")

    plt.title("Nivel medio por curso")
    plt.xlabel("Curso")
    plt.ylabel("Nivel medio")

    plt.tight_layout()
    plt.show()


# GRÁFICO: INTERESES MÁS FRECUENTES
def grafico_intereses(df):
    """
    Muestra la frecuencia de intereses de los usuarios.

    Args:
        df (pd.DataFrame): dataset de usuarios
    """
    todos = df["intereses"].explode()

    plt.figure()
    todos.value_counts().plot(kind="bar")

    plt.title("Intereses más frecuentes")
    plt.xlabel("Interés")
    plt.ylabel("Frecuencia")

    plt.tight_layout()
    plt.show()


# GRÁFICO: RELACIÓN NIVEL VS HORAS DE ESTUDIO
def grafico_relacion_nivel_horas(df):
    """
    Analiza la relación entre el nivel del usuario
    y las horas medias de estudio.

    Args:
        df (pd.DataFrame): dataset de usuarios
    """
    plt.figure()
    df.groupby("nivel")["horas_estudio"].mean().plot(kind="bar")

    plt.title("Horas de estudio por nivel")
    plt.xlabel("Nivel")
    plt.ylabel("Horas medias")

    plt.tight_layout()
    plt.show()


# GRÁFICO: CURSOS MÁS FUERTES
def grafico_cursos_fuertes(df):
    """
    Muestra qué cursos tienen mayor nivel acumulado
    entre todos los usuarios.

    Args:
        df (pd.DataFrame): dataset de usuarios
    """
    cursos = df["cursos"].apply(pd.Series)

    plt.figure()
    cursos.sum().sort_values(ascending=False).plot(kind="bar")

    plt.title("Cursos más dominados por usuarios")
    plt.xlabel("Curso")
    plt.ylabel("Suma total de niveles")

    plt.tight_layout()
    plt.show()


# GRÁFICO: DISTRIBUCIÓN DE HORAS DE ESTUDIO
def grafico_horas_estudio(df):
    """
    Muestra la distribución de horas de estudio de los usuarios.

    Args:
        df (pd.DataFrame): dataset de usuarios
    """
    plt.figure()
    df["horas_estudio"].plot(kind="hist", bins=5, width=1)

    plt.title("Distribución de horas de estudio")
    plt.xlabel("Horas de estudio")
    plt.ylabel("Frecuencia")

    plt.tight_layout()
    plt.show()


# FUNCIÓN PRINCIPAL
def graficos():
    """
    Ejecuta el análisis visual completo del dataset.

    Incluye:
        - Distribución de variables categóricas
        - Análisis de variables numéricas
        - Relaciones entre variables
        - Análisis de cursos e intereses
    """
    df = cargar_datos()

    grafico_niveles(df)
    grafico_estudios(df)
    grafico_horas_estudio(df)
    grafico_intereses(df)
    grafico_relacion_nivel_horas(df)
    grafico_cursos_fuertes(df)
    grafico_promedio_nivel_cursos(df)


# EJECUCIÓN DEL SCRIPT
graficos()