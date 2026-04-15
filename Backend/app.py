# ============================================================
# APLICACIÓN WEB - RECOMENDADOR DE CURSOS
# ============================================================
# Este archivo implementa una aplicación web con Flask que permite:
#
# 1. Mostrar una interfaz web para el usuario
# 2. Recibir el ID de usuario desde un formulario HTML
# 3. Ejecutar el modelo de recomendación de cursos
# 4. Mostrar recomendaciones personalizadas en pantalla
# 5. Servir como interfaz final del sistema de IA
#
# Esta capa conecta el modelo de Machine Learning con el usuario final.
# ============================================================


# IMPORTACIÓN DE BIBLIOTECAS
from pathlib import Path

from flask import Flask, render_template, request
from ModeloAI.model import recomendar

#RUTAS
BASE_DIR = Path(__file__).resolve().parent.parent

# INICIALIZACIÓN DE FLASK
app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "Frontend" / "templates"),
    static_folder=str(BASE_DIR / "Frontend" / "static")
)


# RUTA PRINCIPAL
@app.route("/")
def index():
    """
    Muestra la página principal de la aplicación.

    Returns:
        HTML: interfaz de usuario
    """
    return render_template("index.html")


# RUTA DE RECOMENDACIONES
@app.route("/recomendaciones", methods=["POST"])
def recomendaciones():
    """
    Recibe el ID de usuario y devuelve recomendaciones personalizadas.

    Proceso:
        1. Recibe el usuario desde formulario HTML
        2. Llama al modelo de recomendación
        3. Renderiza resultados en la web

    Returns:
        HTML con cursos recomendados
    """
    usuario = int(request.form["usuario"])

    cursos = recomendar(usuario)

    return render_template(
        "recomendaciones.html",
        cursos=cursos
    )


# EJECUCIÓN DE LA APLICACIÓN
if __name__ == "__main__":
    app.run(debug=True)