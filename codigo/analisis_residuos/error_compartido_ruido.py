"""¿Probe y respuesta de Gemma se equivocan para el mismo lado más allá del ruido de la media humana?

El análisis original (fig3, diapositiva «Exploratorio») correlaciona la predicción del probe y la
respuesta esperada de Gemma después de residualizar las dos por M, M², SD y ambigüedad. Pero M es una
medición ruidosa del valor verdadero T (error estándar DE/√N). Controlar por una variable medida con
error deja confusión residual: el probe y Gemma siguen compartiendo la parte de T que M no captura, y
eso genera correlación aunque sus errores propios sean independientes.

Modelo (lineal):  M = T + ε,  pred = α + a·T + u,  E = β + b·T + v,  con ε independiente del resto.
Covarianza parcial dado M:  a·b·Var(T)·Var(ε)/Var(M) + Cov(u, v).
El primer término es lo esperado solo por el ruido; el segundo es lo que nos interesa.
Var(ε) se estima con el promedio de DE²/N. Intervalos: bootstrap por palabras (2.000 réplicas).

Uso: python error_compartido_ruido.py
Entrada: errores de test por palabra y tabla.csv de cada propiedad, en la carpeta de datos del grupo
         (variable de entorno GLASGOW_PILOTO; ver el README).
Salida: resultados/palabra_completa_ultimo_token/analisis_9dim/error_compartido_ruido.csv
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

# ---------- Rutas ----------
RAIZ_REPO = Path(__file__).resolve().parents[2]
GRUPO = Path(os.environ.get("GLASGOW_PILOTO", RAIZ_REPO / "datos" / "glasgow_piloto"))
RAIZ = GRUPO / "resultados_completo" / "palabra_completa_ultimo_token"      # datos por palabra (no están en el repo)
SALIDA = RAIZ_REPO / "resultados" / "palabra_completa_ultimo_token" / "analisis_9dim" / "error_compartido_ruido.csv"

DIMS = ["VAL", "AROU", "DOM", "GEND", "CNC", "IMAG", "FAM", "SIZE", "AOA"]
N_BOOT, SEMILLA = 2000, 42
K = np.arange(1, 10)                   # valores posibles de la escala (se recorta a 1..7 si corresponde)


def cargar(dim):
    """Arma, para las palabras de test de una propiedad, la predicción del probe, la respuesta esperada
    de Gemma (E), la media humana (M), la matriz de controles y la varianza de M (DE²/N)."""
    err = pd.read_csv(next((RAIZ / dim / "ridge").glob("errores_test_*.csv")))
    tabla = pd.read_csv(RAIZ / dim / "tabla.csv")
    ks = [k for k in K if f"p_{k}" in tabla.columns]   # escalas de 1 a 9 o de 1 a 7
    d = err.merge(tabla[["palabra_id", "humanos_N"] + [f"p_{k}" for k in ks]], on="palabra_id",
                  how="left", validate="one_to_one")
    # Probabilidades que Gemma asigna a cada número de la escala, renormalizadas para que sumen 1
    P = d[[f"p_{k}" for k in ks]].to_numpy(float)
    P = P / P.sum(1, keepdims=True)
    M = d["humanos_M"].to_numpy()
    return {
        "pred": d["prediccion"].to_numpy(), "E": P @ np.array(ks), "M": M,
        # Controles: intercepto, M, M² (centrado), DE humana y ambigüedad (palabra con aclaración)
        "X": np.c_[np.ones(len(d)), M, (M - M.mean()) ** 2, d["humanos_SD"],
                   (d["palabra"] != d["palabra_base"]).astype(float)],
        "vn": (d["humanos_SD"] ** 2 / d["humanos_N"]).to_numpy(),   # varianza muestral de M en cada palabra
    }


def residuo(y, X):
    """Residuo de la regresión por MCO de y sobre las columnas de X."""
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def estadisticos(v):
    """r observada (como en el análisis original), r esperada solo por ruido y r corregida."""
    # Residualizar la predicción del probe y la respuesta de Gemma por los mismos controles
    rp, rg = residuo(v["pred"], v["X"]), residuo(v["E"], v["X"])
    cov_obs, var_p, var_g = np.cov(rp, rg)[0, 1], rp.var(ddof=1), rg.var(ddof=1)
    # Var(T) = Var(M) − Var(ε): la varianza de la media humana menos la parte que es ruido
    var_M, var_e = v["M"].var(ddof=1), v["vn"].mean()
    var_T = var_M - var_e
    # Pendientes de probe y Gemma sobre el valor verdadero T (Cov con M = a·Var(T))
    a = np.cov(v["pred"], v["M"])[0, 1] / var_T
    b = np.cov(v["E"], v["M"])[0, 1] / var_T
    f = var_T * var_e / var_M                       # Var(T | M)
    r_obs = cov_obs / np.sqrt(var_p * var_g)
    r_ruido = a * b * f / np.sqrt(var_p * var_g)
    # Correlación descontando la covarianza y las varianzas que aporta la parte de T que M no captura
    r_corr = (cov_obs - a * b * f) / np.sqrt((var_p - a * a * f) * (var_g - b * b * f))
    return r_obs, r_ruido, r_corr


def bootstrap(v, rng):
    """IC 95% percentil de la r corregida, remuestreando palabras con reposición."""
    n = len(v["M"])
    reps = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        reps.append(estadisticos({k: x[i] for k, x in v.items()})[2])
    return np.percentile(reps, [2.5, 97.5])


def main():
    rng = np.random.default_rng(SEMILLA)
    filas = []
    for dim in DIMS:
        v = cargar(dim)
        r_obs, r_ruido, r_corr = estadisticos(v)
        lo, hi = bootstrap(v, rng)
        filas.append({"dim": dim, "n": len(v["M"]), "r_observada": r_obs, "r_solo_ruido": r_ruido,
                      "r_corregida": r_corr, "ic95_inf": lo, "ic95_sup": hi, "supera_ruido": lo > 0})
    tabla = pd.DataFrame(filas)
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    tabla.round(3).to_csv(SALIDA, index=False)
    print(tabla.round(3).to_string(index=False))
    print("guardado en", SALIDA)


if __name__ == "__main__":
    main()
