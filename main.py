import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

RUTA_MODELO = Path(__file__).resolve().with_name("modelo_estres.pkl")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200"],
    allow_methods=["*"],
    allow_headers=["*"],
)


with RUTA_MODELO.open("rb") as archivo:
    modelo = pickle.load(archivo)


class DatosEntrada(BaseModel):
    horas_sueno: float
    horas_trabajo: float
    actividad_fisica: float
    nivel_cansancio: float


@app.post("/predecir")
def predecir(datos: DatosEntrada):
    entrada = pd.DataFrame([datos.model_dump()], columns=modelo.feature_names_in_)
    prediccion = modelo.predict(entrada)[0]
    return {"prediccion": str(prediccion)}


if __name__ == "__main__":
    ejemplos = (
        DatosEntrada(
            horas_sueno=8.0, horas_trabajo=6.0, actividad_fisica=1.5, nivel_cansancio=3.0
        ),
        DatosEntrada(
            horas_sueno=5.0, horas_trabajo=10.0, actividad_fisica=0.5, nivel_cansancio=7.0
        ),
    )

    for ejemplo in ejemplos:
        resultado = predecir(ejemplo)
        print(f"{ejemplo.model_dump()} → estrés {resultado['prediccion']}")
