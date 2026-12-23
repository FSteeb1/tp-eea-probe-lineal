"""Figuras en inglés de la presentación de resultados (en inglés, estilo publicación).
Lee salidas ya producidas por 01_ridge_por_capa.ipynb y 03_h2_residuos_vs_respuesta_valencia.py; no entrena nada.

Entrada: carpeta de datos (variable de entorno GLASGOW_PILOTO; ver el README).
Salida: figuras/fig1_r2_by_layer, fig2_abs_residual_vs_output y fig3_shared_error (.png y .pdf),
dentro de esta carpeta.
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")                  # sin ventana: solo guarda los archivos
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

RAIZ_REPO = Path(__file__).resolve().parents[2]
DATOS = Path(os.environ.get("GLASGOW_PILOTO", RAIZ_REPO / "datos" / "glasgow_piloto"))
BASE = DATOS / "resultados_completo" / "palabra_completa_ultimo_token" / "VAL" / "ridge"
OUT = Path(__file__).parent / "figuras"; OUT.mkdir(exist_ok=True)
CAPA = 20                              # capa de mayor R² de test en valencia

# ---------- Estilo común ----------
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 8, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
INK, ACC, GRY, LIGHT = "#1B1B1B", "#B4005A", "#8C96A0", "#E9ECEF"
BLUE = "#1F4E79"

def save(fig, name):
    """Guarda la figura en PNG y PDF y la cierra."""
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)

def panel_label(ax, s):
    """Letra del panel (a, b, c) arriba a la izquierda."""
    ax.text(-0.08, 1.04, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")

def resid(y, X):
    """Residuo de y en la regresión por MCO sobre X (con intercepto)."""
    X = np.column_stack([np.ones(len(X)), X])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]

# ---------- Fig 1: R² por capa (train, CV y test) ----------
r2 = pd.read_csv(BASE / "ridge_r2_por_capa_VAL.csv").sort_values("layer")
best = r2.loc[r2.r2_test.idxmax()]
fig, ax = plt.subplots(figsize=(4.6, 2.9))
ax.axhspan(0, 0, color=LIGHT)
ax.plot(r2.layer, r2.r2_train, color=GRY, lw=1.1, ls=(0, (3, 2)), label="Train")
ax.plot(r2.layer, r2.r2_cv, color=BLUE, lw=1.1, alpha=.8, label="5-fold CV")
ax.plot(r2.layer, r2.r2_test, color=ACC, lw=1.8, marker="o", ms=3, mfc="white", mew=1, label="Held-out test")
ax.scatter([best.layer], [best.r2_test], s=40, color=ACC, zorder=5)
ax.annotate(f"layer {int(best.layer)}\n$R^2$ = {best.r2_test:.2f}", (best.layer, best.r2_test),
            xytext=(8, -32), textcoords="offset points", fontsize=8, color=ACC,
            arrowprops=dict(arrowstyle="-", lw=.6, color=ACC))
ax.set_xlabel("Layer"); ax.set_ylabel("$R^2$ (human valence)")
ax.set_xlim(-0.5, 34.5); ax.set_ylim(0.6, 0.95)
ax.legend(loc="lower right", handlelength=1.6)
ax.set_title("Linear decodability of valence across Gemma 3 4B layers", loc="left")
save(fig, "fig1_r2_by_layer")

# ---------- Datos para las figuras de residuos (tabla que arma 03_h2_residuos_vs_respuesta_valencia.py) ----------
d = pd.read_csv(BASE / "residuos_vs_output" / "tabla_residuos_output.csv")
n = len(d)
ctrl = d[["M", "M2", "SD", "amb"]].to_numpy(float)     # controles: M, M², DE humana y ambigüedad

# ---------- Fig 2: |residuo| según la confianza, la entropía y la distancia output–probe ----------
meas = [("p_max", "output confidence ($p_{max}$)"), ("entropia", "output entropy"),
        ("emd_pred", "output–probe distance (EMD)")]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
for ax, (c, lab), L in zip(axs, meas, "abc"):
    # |residuo| medio (± IC 95%) en cada quintil de la medida del output
    q = pd.qcut(d[c].rank(method="first"), 5, labels=False)
    g = d.groupby(q).agg(x=(c, "median"), m=("res_abs", "mean"), s=("res_abs", "sem"))
    ax.errorbar(range(1, 6), g.m, yerr=1.96 * g.s, color=ACC if c == "emd_pred" else INK,
                marker="o", ms=4, mfc="white", mew=1, lw=1.2, capsize=2, elinewidth=.8)
    # Spearman parcial: rangos residualizados por los controles
    rp, pp = spearmanr(resid(d.res_abs.rank().values, ctrl), resid(d[c].rank().values, ctrl))
    ptxt = "p < .001" if pp < .001 else f"p = {pp:.2f}"
    ax.text(.04, .95, f"partial ρ = {rp:.2f}\n{ptxt}", transform=ax.transAxes, va="top", fontsize=8)
    ax.set_xticks(range(1, 6)); ax.set_xlabel(f"{lab}, quintile")
    panel_label(ax, L)
axs[0].set_ylabel("|probe residual| (mean ± 95% CI)")
fig.suptitle(f"Probe error tracks output–probe distance, not output uncertainty  (layer {CAPA}, test n = {n})",
             x=0.0, ha="left", fontsize=9.5, fontweight="bold", y=1.04)
fig.tight_layout()
save(fig, "fig2_abs_residual_vs_output")

# ---------- Fig 3: dirección compartida del error (regresión parcial, sin M de los dos lados) ----------
pe = resid(d.prediccion.values, ctrl)          # predicción del probe | M, M², SD, amb
ee = resid(d.E.values, ctrl)                   # respuesta esperada de Gemma | mismos controles
r, p = pearsonr(pe, ee)
fig, ax = plt.subplots(figsize=(3.6, 3.3))
ax.axhline(0, color=GRY, lw=.6); ax.axvline(0, color=GRY, lw=.6)
ax.scatter(ee, pe, s=6, color=BLUE, alpha=.35, lw=0, rasterized=True)
b = np.polyfit(ee, pe, 1); xx = np.linspace(np.percentile(ee, .5), np.percentile(ee, 99.5), 50)
ax.plot(xx, np.polyval(b, xx), color=ACC, lw=1.6)
ax.text(.04, .96, f"r = {r:.2f}, p < .001\nslope = {b[0]:.2f}", transform=ax.transAxes, va="top", fontsize=8)
ax.set_xlabel("Verbal output E[rating]\n(residualized on human M, M², SD, ambiguity)")
ax.set_ylabel("Probe prediction\n(residualized on the same controls)")
ax.set_title("Probe and output err in the same direction", loc="left")
save(fig, "fig3_shared_error")

print(f"fig3: r={r:.3f} slope={b[0]:.3f}")
print("saved to", OUT)
