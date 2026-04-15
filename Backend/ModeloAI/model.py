
#MODELO DE RECOMENDACIÓN DE CURSOS
# ============================================================
# Este script implementa un sistema de recomendación de cursos
# basado en aprendizaje no supervisado (KMeans clustering).
#
# El objetivo es agrupar usuarios con características similares
# para recomendar cursos según el comportamiento del grupo.
#
# Flujo del programa:
# 1. Carga de datos desde JSON
# 2. Preprocesamiento de datos
# 3. Entrenamiento del modelo KMeans
# 4. Generación de recomendaciones
# 5. Evaluación del modelo
# 6. Ejecución y visualización de resultados
# ============================================================

#IMPORTACIÓN DE BIBLIOTECAS
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from ModeloAI.utils import preparar_datos

# RUTAS DEL PROYECTO
BASE_DIR = Path(__file__).resolve().parent

ruta_datos = BASE_DIR / "datos.json"

#DECLARACIÓN DE FUNCIONES
# CARGA Y PREPROCESAMIENTO DE DATOS
def cargar_datos():
    """
    Carga el dataset desde un archivo JSON y aplica
    el preprocesamiento definido en utils.

    Returns:
        datosPreparados: Dataset limpio y listo para el modelo
    """
    datos = pd.read_json(ruta_datos)
    datosPreparados = preparar_datos(datos)
    return datosPreparados

#ENTRENAMIENTO DEL MODELO
def entrenar_modelo():
    """
    Entrena un modelo KMeans para agrupar usuarios según
    sus características numéricas.

    Returns:
        - df (pd.DataFrame): Dataset con columna 'grupo'
        - modelo: modelo entrenado
    """
    df = cargar_datos()

    X = df.drop("usuario_id", axis=1) #Quitamos el identificador porque no sirve para agrupar.

    modelo = KMeans(n_clusters=2) #Dos grupos
    modelo.fit(X)

    df["grupo"] = modelo.labels_ #Guardamos a qué grupo pertenece cada usuario

    return df, modelo

# SISTEMA DE RECOMENDACIÓN
def recomendar(usuario_id):
    """
    Genera recomendaciones basadas en usuarios del mismo grupo.

    Args:
        usuario_id (int): ID del usuario objetivo

    Returns:
        pd.Series: Ranking de características/cursos recomendados
    """

    df, modelo = entrenar_modelo()

    # Identificación del grupo del usuario
    grupo_usuario = df[df["usuario_id"] == usuario_id]["grupo"].values[0] 
    
    # Filtrado de usuarios similares
    usuarios_similares = df[df["grupo"] == grupo_usuario] 

    #Detectar automáticamente columnas de cursos
    columnas_cursos = [
        col for col in df.columns
        if col not in ["usuario_id", "nivel", "estudios", "intereses", "horas_estudio", "grupo"]
    ]
    
    # Cálculo de tendencias del grupo
    recomendaciones = usuarios_similares[columnas_cursos].mean()

    # Orden de mayor a menor relevancia
    recomendaciones = recomendaciones.sort_values(ascending=False)

    return recomendaciones

# EVALUACIÓN DEL MODELO
def evaluar_modelo():
    """
    Evalúa la calidad del clustering mediante métricas internas.

    Métricas utilizadas:
        - Silhouette Score (cohesión y separación de clusters)
        - Inercia (compactación de los clusters)

    Returns:
        métricas del modelo
    """
    df = cargar_datos()

    X = df.drop("usuario_id", axis=1)

    modelo = KMeans(n_clusters=2, random_state=42)
    labels = modelo.fit_predict(X)

    score = silhouette_score(X, labels)

    return {
        "silhouette_score": score,
        "inercia": modelo.inertia_
    }

# EJECUCIÓN DEL MODELO
print("\n==============================")
print(" SISTEMA RECOMENDADOR DE CURSOS")
print("==============================\n")

# ENTRENAMIENTO DEL MODELO
df, modelo = entrenar_modelo()

print("=== ENTRENAMIENTO COMPLETADO ===")
print(f"Usuarios analizados: {len(df)}")
print(f"Grupos creados: {df['grupo'].nunique()}\n")

# PRUEBA DE RECOMENDACIÓN
usuario_test = df["usuario_id"].iloc[0]

print(f"=== PRUEBA DE RECOMENDACIÓN USUARIO {usuario_test} ===")
rec = recomendar(usuario_test)
print(rec.head(5), "\n")

# EVALUACIÓN DEL MODELO
print("=== EVALUACIÓN DEL MODELO ===")
eval_modelo = evaluar_modelo()

silhouette = eval_modelo['silhouette_score']
inercia = eval_modelo['inercia']

print(f"Silhouette Score: {silhouette:.4f}")
print("NOTA: Cuanto MÁS ALTO sea este valor, mejor están separados los grupos (mejor clustering)\n")

print(f"Inercia: {inercia:.2f}")
print("NOTA: Cuanto MÁS BAJO sea este valor, más compactos y mejores son los grupos\n")


# INTERPRETACIÓN AUTOMÁTICA
print("=== INTERPRETACIÓN RÁPIDA ===")

if silhouette > 0.5:
    print("RESULTADO: Modelo bastante bueno (clusters bien separados)")
elif silhouette > 0.3:
    print("RESULTADO: Modelo aceptable, pero mejorable")
else:
    print("RESULTADO: Modelo débil, los grupos no están bien separados")

print("\n=== PROCESO FINALIZADO CORRECTAMENTE ===")