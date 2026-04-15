# Importación de bibliotecas
import pandas as pd
import unicodedata
import re

#DECLARACIÓN DE FUNCIONES
def limpiar_texto(texto):
    """
    Normaliza texto:
    1. Convierte a minúsculas
    2. Elimina acentos
    3. Elimina caracteres especiales

    Args:
        texto (str): Texto original

    Returns:
        str: Texto limpio
    """
    if not isinstance(texto, str):
        return texto

    # Convertir a minúsculas
    texto = texto.lower()

    # Eliminar acentos
    texto = unicodedata.normalize('NFKD', texto)
    texto = ''.join(c for c in texto if not unicodedata.combining(c))

    # Eliminar caracteres especiales
    texto = re.sub(r'[^a-z0-9\s]', '', texto)

    return texto


def limpiar_datos(df):
    """
    Aplica limpieza de texto a columnas categóricas y listas.

    1. Limpia columnas de texto (nivel, estudios)
    2. Limpia listas de intereses

    Args:
        df (pd.DataFrame): DataFrame original

    Returns:
        pd.DataFrame: DataFrame con texto normalizado
    """
    columnas_texto = ["nivel", "estudios"]

    # Limpiar columnas simples
    for col in columnas_texto:
        df[col] = df[col].apply(limpiar_texto)

    # Limpiar listas de intereses
    df["intereses"] = df["intereses"].apply(
        lambda lista: [limpiar_texto(i) for i in lista]
    )

    return df


def expandir_cursos(df):
    """
    Expande la columna 'cursos' (diccionario) en columnas numéricas.

    Ejemplo:
    {"python": 5, "sql": 4}
    → python | sql

    Args:
        df (pd.DataFrame): DataFrame con columna 'cursos'

    Returns:
        pd.DataFrame: DataFrame con cursos separados en columnas
    """
    cursos_df = pd.json_normalize(df["cursos"])
    df = pd.concat([df.drop("cursos", axis=1), cursos_df], axis=1)

    return df


def transformar_nivel(df):
    """
    Convierte la columna 'nivel' a valores numéricos.

    principiante → 0
    intermedio   → 1
    avanzado     → 2

    Args:
        df (pd.DataFrame): DataFrame con columna 'nivel'

    Returns:
        pd.DataFrame: DataFrame con nivel codificado
    """
    mapa_niveles = {
        "principiante": 0,
        "intermedio": 1,
        "avanzado": 2
    }

    df["nivel"] = df["nivel"].map(mapa_niveles)

    return df


def transformar_estudios(df):
    """
    Convierte la columna 'estudios' a valores numéricos.

    bachillerato → 0
    fp           → 1
    universidad  → 2
    master       → 3
    doctorado    → 4

    Args:
        df (pd.DataFrame): DataFrame con columna 'estudios'

    Returns:
        pd.DataFrame: DataFrame con estudios codificados
    """
    mapa_estudios = {
        "bachillerato": 0,
        "fp": 1,
        "universidad": 2,
        "master": 3,
        "doctorado": 4
    }

    df["estudios"] = df["estudios"].map(mapa_estudios)

    return df


def transformar_intereses(df):
    """
    Convierte la columna 'intereses' en variables binarias (one-hot encoding).

    Cada interés se convierte en una columna:
    - 1 si el usuario lo tiene
    - 0 si no

    Args:
        df (pd.DataFrame): DataFrame con columna 'intereses'

    Returns:
        pd.DataFrame: DataFrame con intereses codificados
    """
    intereses_unicos = set(i for lista in df["intereses"] for i in lista)

    for interes in intereses_unicos:
        df[f"interes_{interes}"] = df["intereses"].apply(
            lambda x: 1 if interes in x else 0
        )

    df = df.drop("intereses", axis=1)

    return df


def preparar_datos(df):
    """
    Realiza una normalización de los datos.

    1. Limpia texto
    2. Expande cursos
    3. Codifica nivel
    4. Codifica estudios
    5. Convierte intereses en variables binarias

    Args:
        df (pd.DataFrame): DataFrame original

    Returns:
        pd.DataFrame: DataFrame listo para el modelo
    """
    df = limpiar_datos(df)
    df = expandir_cursos(df)
    df = transformar_nivel(df)
    df = transformar_estudios(df)
    df = transformar_intereses(df)

    return df