# MVP Performance Lab

Aplicación web simple en Streamlit para calcular y predecir `performance_score`.

## Contexto del proyecto

Antes de ejecutar la aplicación, se debe revisar el trabajo desarrollado en el notebook `parcial03.ipynb`.

En ese notebook se realiza el flujo principal de Machine Learning, incluyendo:

* Análisis del dataset original.
* Preparación de datos.
* Selección de variables predictoras.
* Entrenamiento de modelos.
* Evaluación mediante métricas de regresión.
* Selección del modelo predictivo.
* Guardado de los modelos entrenados.

A partir del trabajo desarrollado en `parcial03.ipynb` se generan los archivos `.pkl` requeridos por la aplicación web.

## Archivos esperados

Copia dentro de la carpeta `models/` los archivos generados desde el notebook:

* `modelo_regresion_lineal_performance_score.pkl`
* `modelo_svr_performance_score.pkl`
* `model_metadata.json` opcional, pero recomendado

La estructura debe quedar así:

```text
app.py
requirements.txt
models/
  modelo_regresion_lineal_performance_score.pkl
  modelo_svr_performance_score.pkl
  model_metadata.json
```

## Instalación

Se recomienda utilizar Python 3.12 y un entorno virtual.

```bash
python -m venv venv
```

En Windows:

```bash
venv\Scripts\activate
```

Luego instala las dependencias:

```bash
pip install -r requirements.txt
```

## Ejecución

```bash
streamlit run app.py
```

## Funcionalidades

1. Calcular `performance_score` mediante el modelo de Regresión Lineal.
2. Predecir `performance_score` mediante el modelo SVR.
3. Ingresar valores manualmente.
4. Generar un sample aleatorio similar al dataset original.

## Nota metodológica

El modelo lineal se interpreta como una referencia analítica, ya que su desempeño casi perfecto sugiere que aproxima la fórmula interna del `performance_score`.

El modelo SVR se utiliza como alternativa predictiva, ya que permite estimar el `performance_score` sin asumir directamente una relación lineal perfecta entre las variables.

Por lo tanto, la aplicación separa ambos usos:

* La Regresión Lineal se utiliza como aproximación al cálculo exacto del score.
* SVR se utiliza como modelo predictivo principal.

