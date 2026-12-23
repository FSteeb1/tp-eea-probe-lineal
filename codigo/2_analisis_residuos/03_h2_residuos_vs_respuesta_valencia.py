# %% [markdown]
# # Residuos del probe vs. output del LLM
# Usa los residuos YA calculados por 01_ridge_por_capa.ipynb (sección 10): test set, mejor capa.
# No reentrena nada. Sirve igual en Colab (pegar como celdas) o local.
#
# Residuo = predicción del probe − humanos_M  (positivo: el probe sobreestima)
# Medidas del output de Gemma (distribución sobre 1..9, renormalizada):
#   p_max, entropía, esperanza E, varianza V,
#   |E − pred|  (distancia entre lo que el modelo dice y lo que representa),
#   EMD(output, pred) = Σ p_k |k − pred|  (Wasserstein-1 a la predicción del probe)
# Controles: M, M² (U invertida), SD humana, ambigüedad.

# %% Configuración
import os
from pathlib import Path

DIMENSION = "VAL"
EXPERIMENTO = "palabra_completa_ultimo_token"
CAPA = 20  # mejor capa (R² test 0,839) según ridge_r2_por_capa_VAL.csv

# Carpeta de datos: variable de entorno GLASGOW_PILOTO (ver el README). Si no está
# definida, se usa datos/glasgow_piloto del repo. Pegado como celdas en un notebook no existe
# __file__: en ese caso se supone que se corre desde codigo/2_analisis_residuos/.
try:
    RAIZ_REPO = Path(__file__).resolve().parents[2]
except NameError:
    RAIZ_REPO = Path("../..")
CARPETA = Path(os.environ.get("GLASGOW_PILOTO", RAIZ_REPO / "datos" / "glasgow_piloto"))

ENTRADA = CARPETA / "resultados_completo" / EXPERIMENTO / DIMENSION   # tabla.csv con el output de Gemma
RIDGE = ENTRADA / "ridge"                                             # errores de test que guardó 01_ridge_por_capa
SALIDA = RIDGE / "residuos_vs_output"
SALIDA.mkdir(parents=True, exist_ok=True)

# %% Datos
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

# tabla.csv tiene, por palabra, la distribución de la respuesta de Gemma (p_1 ... p_9);
# el archivo de errores, la predicción del probe y el residuo en las palabras de test
tabla = pd.read_csv(ENTRADA / "tabla.csv")
err = pd.read_csv(RIDGE / f"errores_test_{DIMENSION}_capa{CAPA}.csv")
d = err.merge(tabla.drop(columns=["palabra", "palabra_base", "humanos_M", "humanos_SD"]),
              on="palabra_id", how="left", validate="one_to_one")
assert d["p_1"].notna().all(), "faltan palabras de test en tabla.csv"
print("n test:", len(d))

K = np.arange(1, 10)
P = d[[f"p_{k}" for k in K]].to_numpy(float)
P = P / P.sum(1, keepdims=True)                     # renormalizar sobre 1..9
pred = d["prediccion"].to_numpy()

d["res"] = d["error"]                               # con signo
d["res_abs"] = d["error_abs"]
d["p_max"] = P.max(1)
d["entropia"] = -(P * np.log(np.clip(P, 1e-30, None))).sum(1)   # nats; máx ln 9 = 2,20
d["E"] = P @ K
d["V"] = P @ K**2 - d["E"] ** 2
d["dist_E_pred"] = d["E"] - pred                    # con signo: output − probe
d["emd_pred"] = (P * np.abs(K[None] - pred[:, None])).sum(1)
d["err_output"] = d["E"] - d["humanos_M"]           # error del output vs humanos
d["M"] = d["humanos_M"]
d["M2"] = (d["M"] - d["M"].mean()) ** 2
d["amb"] = (d["palabra"] != d["palabra_base"]).astype(int)
d["SD"] = d["humanos_SD"]

MEDIDAS = ["p_max", "entropia", "V", "emd_pred", "err_output"]  # E − pred excluido: tautológico
# Versiones estandarizadas (z) para que los coeficientes de las regresiones sean comparables
for c in MEDIDAS + ["SD"]:
    d[c + "_z"] = (d[c] - d[c].mean()) / d[c].std()

# %% 1. Descriptivo
print(d[["res", "res_abs"] + MEDIDAS].describe().T.round(3))

# %% 2. Spearman crudo y parcial (residualizando por M, M²)
def resid(y, df):
    X = np.column_stack([np.ones(len(df)), df["M"], df["M2"]])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]

filas = []
for objetivo in ["res_abs", "res"]:
    for med in MEDIDAS:
        r, p = spearmanr(d[objetivo], d[med])
        ry = resid(d[objetivo].rank().to_numpy(float), d)
        rx = resid(d[med].rank().to_numpy(float), d)
        rp, pp = spearmanr(ry, rx)
        filas.append(dict(residuo=objetivo, medida=med, rho=r, p=p, rho_parcial_M=rp, p_parcial=pp))
tab_rho = pd.DataFrame(filas)
print(tab_rho.round(3).to_string(index=False))
tab_rho.to_csv(SALIDA / "spearman.csv", index=False)

# %% 3. Regresiones (HC3) controlando M, M², SD, ambigüedad
modelos = {
    "abs ~ p_max": "res_abs ~ p_max_z + M + M2 + SD_z + amb",
    "abs ~ entropia": "res_abs ~ entropia_z + M + M2 + SD_z + amb",
    "abs ~ varianza": "res_abs ~ V_z + M + M2 + SD_z + amb",
    "abs ~ EMD(output, probe)": "res_abs ~ emd_pred_z + M + M2 + SD_z + amb",
    "signo ~ error output": "res ~ err_output_z + M + M2 + SD_z + amb",
}
filas = []
for nombre, f in modelos.items():
    fit = smf.ols(f, data=d).fit(cov_type="HC3")
    v = f.split("~")[1].split("+")[0].strip()
    filas.append(dict(modelo=nombre, b=fit.params[v], ic_inf=fit.conf_int().loc[v, 0],
                      ic_sup=fit.conf_int().loc[v, 1], p=fit.pvalues[v], R2=fit.rsquared))
tab_reg = pd.DataFrame(filas)
print(tab_reg.round(4).to_string(index=False))
tab_reg.to_csv(SALIDA / "regresiones.csv", index=False)

# %% 4. |residuo| por quintil de cada medida
fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
for ax, med, lab in zip(axs, ["p_max", "entropia", "V", "emd_pred"],
                        ["p de la respuesta más probable", "entropía (nats)", "varianza del output",
                         "EMD(output, probe)"]):
    q = pd.qcut(d[med].rank(method="first"), 5, labels=False)
    g = d.groupby(q)["res_abs"].agg(["mean", "sem"])
    ax.errorbar(range(1, 6), g["mean"], yerr=1.96 * g["sem"], marker="o", color="#C2185B", capsize=3)
    ax.set_xlabel(f"quintil de {lab}", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("|residuo del probe|")
fig.suptitle(f"|Residuo| del probe (capa {CAPA}) según el output de Gemma — test, n={len(d)}",
             x=0.01, ha="left")
plt.tight_layout()
fig.savefig(SALIDA / "abs_residuo_por_quintil.png", dpi=200)

# %% 5. Con signo: residuo del probe vs error del output
fig, ax = plt.subplots(figsize=(5, 4.5))
ax.scatter(d["err_output"], d["res"], s=8, alpha=0.35, color="#1F4E79", edgecolor="none")
ax.axhline(0, color="gray", lw=0.8); ax.axvline(0, color="gray", lw=0.8)
r, _ = spearmanr(d["err_output"], d["res"])
ax.set_xlabel("error del output (E − M humano)")
ax.set_ylabel("residuo del probe (pred − M humano)")
ax.set_title(f"ρ = {r:.2f}", loc="left")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
fig.savefig(SALIDA / "residuo_vs_error_output.png", dpi=200)

d.to_csv(SALIDA / "tabla_residuos_output.csv", index=False)
print("Guardado en", SALIDA)
