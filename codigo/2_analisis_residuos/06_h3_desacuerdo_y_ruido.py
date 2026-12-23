"""H3: ¿el probe se equivoca más en las palabras con más desacuerdo humano, más allá del ruido de la media?

1. MCO del |error del probe| sobre la DE humana, controlando M, M² y ambigüedad, con errores HC3.
   Se ajusta con la DE en puntos de la escala y estandarizada (mismo modelo, mismos p-valores), y se
   corrige por comparaciones múltiples con Benjamini-Hochberg (nueve pruebas, una por propiedad).
2. Lo esperable solo por ruido: se simula un probe igual de bueno en todas las palabras, cuyo error es
   u + ε, con u ~ N(0, σ²) común a todas y ε ~ N(0, DE²/N) el ruido de la media de cada palabra
   (σ² = ECM − promedio de DE²/N). En cada simulación se ajusta la misma regresión; la pendiente
   esperada es el promedio y su intervalo, los percentiles 2,5 y 97,5.

Uso: python 06_h3_desacuerdo_y_ruido.py
Entrada: errores de test y tabla.csv de cada propiedad, en GLASGOW_PILOTO (ver el README).
Salida: en resultados/palabra_completa_ultimo_token/analisis_9dim/, tabla_residuo_vs_SD_ols.csv (DE
estandarizada), tabla_residuo_vs_SD_ols_puntos.csv (DE en puntos) y tabla_residuo_vs_SD_mecanico.csv.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

# ---------- Rutas ----------
RAIZ_REPO = Path(__file__).resolve().parents[2]
DATOS = Path(os.environ.get("GLASGOW_PILOTO", RAIZ_REPO / "datos" / "glasgow_piloto"))
RAIZ = DATOS / "resultados_completo" / "palabra_completa_ultimo_token"      # datos por palabra
SALIDA = RAIZ_REPO / "resultados" / "palabra_completa_ultimo_token" / "analisis_9dim"

DIMS = ["VAL", "AROU", "DOM", "GEND", "CNC", "FAM", "SIZE", "IMAG", "AOA"]
N_SIM, SEMILLA = 1000, 42
MODELO = "error_abs ~ {de} + M + M2 + amb"       # |error| sobre la DE, con los controles de H2 y H3


def cargar(dim):
    """Errores de test de la propiedad (capa guardada por 01_ridge_por_capa) con la N de cada palabra."""
    err = pd.read_csv(next((RAIZ / dim / "ridge").glob("errores_test_*_capa*.csv")))
    n = pd.read_csv(RAIZ / dim / "tabla.csv", usecols=["palabra_id", "humanos_N"])
    d = err.merge(n, on="palabra_id", how="left", validate="one_to_one")
    d["M"], d["SD"] = d["humanos_M"], d["humanos_SD"]
    d["M2"] = (d["M"] - d["M"].mean()) ** 2                       # término cuadrático, centrado
    d["amb"] = (d["palabra"] != d["palabra_base"]).astype(int)    # palabra con aclaración entre paréntesis
    d["SD_z"] = (d["SD"] - d["SD"].mean()) / d["SD"].std()
    return d


def coeficiente(d, formula, var):
    """Coeficiente de var, IC 95% y p-valor de una regresión MCO con errores HC3."""
    fit = smf.ols(formula, data=d).fit(cov_type="HC3")
    lo, hi = fit.conf_int().loc[var]
    return {"b": fit.params[var], "lo": lo, "hi": hi, "p": fit.pvalues[var]}


def pendiente_por_ruido(d, rng):
    """Pendiente de |error| sobre la DE estandarizada si el único error extra fuera el ruido de M."""
    se2 = (d["SD"] ** 2 / d["humanos_N"]).to_numpy()              # varianza de la media de cada palabra
    sigma2 = (d["error"] ** 2).mean() - se2.mean()                # error común a todas las palabras
    X = np.column_stack([np.ones(len(d)), d["SD_z"], d["M"], d["M2"], d["amb"]])
    H = np.linalg.pinv(X)                                         # coeficientes de MCO = H @ y
    u = rng.normal(0, np.sqrt(sigma2), (N_SIM, len(d)))
    eps = rng.normal(0, 1, (N_SIM, len(d))) * np.sqrt(se2)
    b = (np.abs(u + eps) @ H.T)[:, 1]                             # coeficiente de SD_z en cada simulación
    return {"b_mecanico": b.mean(), "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5)}


def main():
    rng = np.random.default_rng(SEMILLA)
    puntos, z, mec = [], [], []
    for dim in DIMS:
        d = cargar(dim)
        puntos.append({"dim": dim, **coeficiente(d, MODELO.format(de="SD"), "SD")})
        crudo = coeficiente(d, "error_abs ~ SD_z", "SD_z")        # sin controles, como referencia
        z.append({"dim": dim, **coeficiente(d, MODELO.format(de="SD_z"), "SD_z"),
                  "b_crudo": crudo["b"], "p_crudo": crudo["p"], "media_abs": d["error_abs"].mean()})
        mec.append({"dim": dim, **pendiente_por_ruido(d, rng)})

    puntos = pd.DataFrame(puntos).set_index("dim")
    # Benjamini-Hochberg sobre los nueve p-valores (controla la proporción de falsos positivos)
    puntos["p_bh"] = multipletests(puntos["p"], method="fdr_bh")[1]
    puntos.to_csv(SALIDA / "tabla_residuo_vs_SD_ols_puntos.csv")
    pd.DataFrame(z).set_index("dim").to_csv(SALIDA / "tabla_residuo_vs_SD_ols.csv")
    pd.DataFrame(mec).set_index("dim").round(4).to_csv(SALIDA / "tabla_residuo_vs_SD_mecanico.csv")
    print(puntos.round(4).to_string())
    print(f"Significativas con BH: {(puntos.p_bh < .05).sum()} de {len(puntos)}")


if __name__ == "__main__":
    main()
