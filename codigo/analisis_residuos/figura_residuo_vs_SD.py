"""Residuo del probe contra la DE humana (valencia, capa 20, test). Figura del grupo, en inglés,
con el mismo estilo que la presentación de resultados. No entrena nada: lee los errores de test
que guardó sofiallav2.ipynb.

Entrada: carpeta de datos del grupo (variable de entorno GLASGOW_PILOTO; ver el README).
Salida: figuras/fig4_residual_vs_SD.{png,pdf}, dentro de esta carpeta.
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")                  # sin ventana: solo guarda los archivos
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

RAIZ_REPO = Path(__file__).resolve().parents[2]
GRUPO = Path(os.environ.get("GLASGOW_PILOTO", RAIZ_REPO / "datos" / "glasgow_piloto"))
BASE = GRUPO / "resultados_completo" / "palabra_completa_ultimo_token" / "VAL" / "ridge"
OUT = Path(__file__).parent / "figuras"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
    "pdf.fonttype": 42})
INK, ACC, GRY, BLUE = "#1B1B1B", "#B4005A", "#8C96A0", "#1F4E79"

# Errores de test por palabra: media humana M, DE humana y residuo e = predicción − M
d = pd.read_csv(BASE / "errores_test_VAL_capa20.csv")
M, SD, e = d.humanos_M.values, d.humanos_SD.values, d.error.values
ae = np.abs(e)

def resid(y, X):
    """Residuo de y en la regresión por MCO sobre X (con intercepto)."""
    X = np.column_stack([np.ones(len(X)), X]); return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
# Controles para la correlación parcial: M y M² (el desacuerdo es mayor en las palabras de valor medio)
ctrl = np.column_stack([M, (M - M.mean()) ** 2])

fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
# Panel a: residuo con signo contra la DE, con recta de MCO y correlación de Spearman
ax = axs[0]
ax.scatter(SD, e, s=6, color=BLUE, alpha=.35, lw=0, rasterized=True)
ax.axhline(0, color=GRY, lw=.7, ls="--")
b = np.polyfit(SD, e, 1); xx = np.linspace(SD.min(), SD.max(), 50)
ax.plot(xx, np.polyval(b, xx), color=ACC, lw=1.6)
r, p = spearmanr(SD, e)
ax.text(.04, .96, f"ρ = {r:.2f}" + (", p < .001" if p < .001 else f", p = {p:.2f}") + f"\nslope = {b[0]:.2f}",
        transform=ax.transAxes, va="top", fontsize=8)
ax.set_xlabel("Human SD (valence)"); ax.set_ylabel("Probe residual (pred − human M)")
ax.set_title("Signed error", loc="left")
ax.text(-0.20, 1.06, "a", transform=ax.transAxes, fontsize=11, fontweight="bold")
# Panel b: |residuo| medio por quintil de DE (± IC 95%), y Spearman parcial controlando M y M²
ax = axs[1]
q = pd.qcut(pd.Series(SD).rank(method="first"), 5, labels=False)
g = pd.DataFrame({"q": q, "a": ae, "sd": SD}).groupby("q").agg(m=("a", "mean"), s=("a", "sem"), x=("sd", "median"))
ax.errorbar(g.x, g.m, yerr=1.96 * g.s, color=ACC, marker="o", ms=4, mfc="white", mew=1, lw=1.2, capsize=2, elinewidth=.8)
r0, p0 = spearmanr(SD, ae)
# Spearman parcial: correlación entre los rangos de |e| y de DE, después de residualizarlos por M y M²
rp, pp = spearmanr(resid(pd.Series(ae).rank().values, ctrl), resid(pd.Series(SD).rank().values, ctrl))
f = lambda p: "p < .001" if p < .001 else f"p = {p:.2f}"
ax.text(.04, .96, f"ρ = {r0:.2f}, {f(p0)}\npartial ρ (M, M²) = {rp:.2f}, {f(pp)}", transform=ax.transAxes, va="top", fontsize=8)
ax.set_xlabel("Human SD, quintile median"); ax.set_ylabel("|probe residual| (mean ± 95% CI)")
ax.set_title("Absolute error", loc="left")
ax.text(-0.20, 1.06, "b", transform=ax.transAxes, fontsize=11, fontweight="bold")
fig.suptitle(f"Probe residuals vs. human disagreement  (layer 20, test n = {len(d)})",
             x=0.0, ha="left", fontsize=9.5, fontweight="bold", y=1.05)
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(OUT / f"fig4_residual_vs_SD.{ext}")
print(f"signed rho={r:.3f} p={p:.2g} slope={b[0]:.3f} | abs rho={r0:.3f} p={p0:.2g} partial={rp:.3f} p={pp:.2g}")
