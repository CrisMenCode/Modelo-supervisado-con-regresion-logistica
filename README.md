# Clasificación del nivel de estrés con regresión logística

Proyecto de aprendizaje supervisado que predice un nivel de estrés (`bajo`, `medio` o `alto`) a partir de cuatro variables. El modelo se entrena con scikit-learn y se puede consultar mediante una API de FastAPI.

## Archivos del proyecto

| Archivo | Función |
| --- | --- |
| `estres_dataset.csv` | Contiene 300 registros con las variables predictoras y la etiqueta `nivel_estres`. |
| `entrenar.py` | Entrena, evalúa y guarda el modelo. |
| `modelo_estres.pkl` | Modelo entrenado que carga la API al iniciar. |
| `main.py` | Define la API y permite ejecutar dos predicciones de ejemplo desde la terminal. |

## Instalación

El proyecto se probó con Python 3.14.4. Desde la carpeta del proyecto, crea y activa un entorno virtual en Linux o macOS e instala las dependencias.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pandas fastapi 'pydantic>=2' uvicorn 'scikit-learn==1.9.1'
```

La versión indicada de scikit-learn coincide con la que se usó para guardar `modelo_estres.pkl`.

## Ejecutar la API

El proyecto incluye un modelo entrenado, así que puedes iniciar la API directamente.

```bash
python -m uvicorn main:app --reload
```

Abre la [documentación interactiva](http://127.0.0.1:8000/docs) para probar `POST /predecir`. La configuración de CORS admite solicitudes desde `http://localhost:4200`.

### Solicitar una predicción

Envía los cuatro campos numéricos obligatorios en un cuerpo JSON.

| Campo | Qué representa |
| --- | --- |
| `horas_sueno` | Horas de sueño. |
| `horas_trabajo` | Horas de trabajo. |
| `actividad_fisica` | Valor de actividad física registrado en el conjunto de datos. |
| `nivel_cansancio` | Valor de cansancio registrado en el conjunto de datos. |

```bash
curl -X POST http://127.0.0.1:8000/predecir \
  -H 'Content-Type: application/json' \
  -d '{"horas_sueno":8.0,"horas_trabajo":6.0,"actividad_fisica":1.5,"nivel_cansancio":3.0}'
```

Para esta entrada, la API devuelve lo siguiente.

```json
{"prediccion":"bajo"}
```

Si falta un campo obligatorio o se envía un valor incompatible, la API responde con HTTP `422`. Para ejecutar los dos ejemplos incluidos desde la terminal, usa `python main.py`.

## Volver a entrenar el modelo

```bash
python entrenar.py
```

El script divide los datos de forma estratificada en 240 registros de entrenamiento (80 %) y 60 de prueba (20 %), con semilla `42`. Ajusta `StandardScaler` y `LogisticRegression` con los datos de entrenamiento. Luego imprime la exactitud, el reporte de clasificación y la matriz de confusión, y reemplaza `modelo_estres.pkl`. Si la API está en ejecución, reiníciala para que cargue el modelo actualizado.

La ejecución verificada obtuvo **90 % de exactitud** (54 de 60 predicciones correctas). El conjunto de datos tiene 250 casos de estrés bajo, 47 de medio y 3 de alto. En la prueba, el único caso de estrés alto se clasificó como medio. La exactitud global refleja principalmente el rendimiento en la clase mayoritaria.
