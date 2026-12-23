"""Figuras en castellano para las diapositivas y el video. Solo leen resultados guardados.

Capa de cada propiedad: la de mayor R² de validación cruzada (no la de mayor R² de test).
Con el prompt de Glasgow coincide con la de test en valencia y dominancia; en el resto se corre
de 1 a 3 capas y el R² de test cambia en 0,012 como mucho (tabla capa_por_cv_glasgow.csv).

Uso: python figuras_diapositivas.py

Casi todo sale de las tablas de resultados/ incluidas en el repo. Dos figuras necesitan además los
datos del grupo (variable de entorno GLASGOW_PILOTO, ver el README): la curva de CV contra λ lee el
modelo ridge_modelos_VAL.npz y la del residuo contra M lee los errores de test por palabra. Si esa
carpeta no está, esas dos se saltean con un aviso.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

from estilo import (A9, GRUPO, RES, ORDEN, NOMBRES, INK, ACC, GRY, BLUE,
                    coma, eje_con_coma, guardar)

GLASGOW = GRUPO / "palabra_completa_ultimo_token"           # datos del grupo: .npz y errores por palabra
GLASGOW_RES = RES / "palabra_completa_ultimo_token"         # copia en el repo de los R² por capa
BASE_R2 = RES / "significado_palabra" / "ridge" / "ridge_r2_por_capa.csv"
# Un color fijo por propiedad, el mismo en todas las figuras
COLOR = {"CNC": "#1f77b4", "IMAG": "#ff7f0e", "VAL": "#2ca02c", "AOA": "#d62728", "SIZE": "#9467bd",
         "FAM": "#8c564b", "GEND": "#e377c2", "AROU": "#7f7f7f", "DOM": "#bcbd22"}
P_GLASGOW, P_BASE = "prompt de Glasgow", "prompt base"


def r2_glasgow(dim):
    """R² de train, CV y test por capa de una propiedad (prompt de Glasgow), como lo guardó sofiallav2."""
    sufijo = "GEN" if dim == "GEND" else dim     # la carpeta es GEND pero el archivo dice GEN
    return pd.read_csv(GLASGOW_RES / dim / "ridge" / f"ridge_r2_por_capa_{sufijo}.csv")


def capas_por_cv():
    """Para cada propiedad, la capa de mayor R² de test y la de mayor R² de CV, con sus R² y MSE."""
    filas = []
    for d in ORDEN:
        r = r2_glasgow(d)
        t, c = r.loc[r.r2_test.idxmax()], r.loc[r.r2_cv.idxmax()]
        filas.append({"dim": d, "capa_test": int(t.layer), "r2_test_max": t.r2_test,
                      "mse_capa_test": t.mse_test, "capa_cv": int(c.layer), "r2_cv": c.r2_cv,
                      "r2_test": c.r2_test, "mse_test": c.mse_test})
    return pd.DataFrame(filas).set_index("dim")


def fig_r2_por_capa(cv):
    """R² de test por capa de las 9 propiedades; el punto marca la capa elegida por CV (diapositiva 17)."""
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    for d in cv.sort_values("r2_test", ascending=False).index:
        r = r2_glasgow(d)
        c = cv.loc[d]
        ax.plot(r.layer, r.r2_test, color=COLOR[d], lw=1.6,
                label=f"{NOMBRES[d]} (capa {int(c.capa_cv)}, R² = {coma(c.r2_test, 2)})")
        ax.plot(c.capa_cv, c.r2_test, "o", ms=6, color=COLOR[d], mec="white", mew=1.2, zorder=3)
    ax.set_xlabel("Capa")
    ax.set_ylabel("R² de test")
    ax.set_ylim(0.4, 0.95)
    ax.set_xlim(-0.5, 34.5)
    ax.grid(axis="y", color="#E5E5E5", lw=.7)
    ax.set_title("Prompt de Glasgow: R² por capa (punto = capa elegida por validación cruzada)",
                 loc="left")
    ax.legend(loc="center right", bbox_to_anchor=(-0.075, 0.5), fontsize=8, handlelength=1.6)
    eje_con_coma(ax, "y")
    return guardar(fig, "r2_por_capa_9_propiedades")


def fig_valencia(cv):
    """Valencia: R² de entrenamiento, de CV y de test por capa (diapositiva 18)."""
    r = r2_glasgow("VAL")
    c = cv.loc["VAL"]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(r.layer, r.r2_train, color=GRY, lw=1.3, ls="--", label="Entrenamiento")
    ax.plot(r.layer, r.r2_cv, color=BLUE, lw=1.3, label="Validación cruzada (5 folds)")
    ax.plot(r.layer, r.r2_test, color=ACC, lw=2, marker="o", ms=3.5, mfc="white", mew=1,
            label="Test")
    ax.plot(c.capa_cv, c.r2_test, "o", ms=8, color=ACC, zorder=4)
    ax.annotate(f"capa {int(c.capa_cv)}\nR² = {coma(c.r2_test, 2)}", xy=(c.capa_cv, c.r2_test),
                xytext=(c.capa_cv + 1.5, c.r2_test - 0.07), color=ACC, fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color=ACC, lw=.8))
    ax.set_xlabel("Capa")
    ax.set_ylabel("R² (valencia)")
    ax.set_ylim(0.6, 0.95)
    ax.set_title("Valencia: qué tan bien se lee en cada capa", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    eje_con_coma(ax, "y")
    return guardar(fig, "r2_por_capa_valencia")


def fig_prompts():
    """R² de test por capa con el prompt base (línea llena) y con el de Glasgow (punteada), un panel por propiedad."""
    base = pd.read_csv(BASE_R2)
    fig, axs = plt.subplots(3, 3, figsize=(8.2, 6.6), sharey=True)
    for ax, d in zip(axs.flat, ORDEN):
        b = base[base.dimension == d].sort_values("layer")
        g = r2_glasgow(d)
        ax.plot(b.layer, b.r2_test, color=COLOR[d], lw=1.8)
        ax.plot(g.layer, g.r2_test, color="#444444", lw=1.2, ls="--")
        ax.set_title(NOMBRES[d], loc="left", fontsize=9)
        ax.set_ylim(0.45, 0.93)
        ax.grid(axis="y", color="#E5E5E5", lw=.7)
        eje_con_coma(ax, "y")
    for ax in axs[-1]:
        ax.set_xlabel("Capa")
    for ax in axs[:, 0]:
        ax.set_ylabel("R² de test")
    marcas = [Line2D([], [], color=INK, lw=1.8, label=f"{P_BASE} (no nombra la propiedad)"),
              Line2D([], [], color="#444444", lw=1.2, ls="--", label=f"{P_GLASGOW} (nombra la propiedad)")]
    fig.legend(handles=marcas, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03), fontsize=8.5)
    fig.suptitle("Con y sin nombrar la propiedad en el prompt", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    return guardar(fig, "comparacion_prompts")


def fig_h2():
    """H2. a: coeficiente de p_max sobre el |error| del probe (MCO, HC3, ± IC 95%);
    b: correlación entre el error del probe y el de la respuesta de Gemma. Lee la tabla de
    analisis_9_dimensiones.ipynb."""
    t = pd.read_csv(A9 / "tabla_residuo_vs_output_9dim.csv").set_index("dim")
    y = np.arange(len(ORDEN))[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.7), sharey=True,
                               gridspec_kw={"width_ratios": [1.15, 1]})
    for yi, d in zip(y, ORDEN):
        f = t.loc[d]
        a.errorbar(f["b p_max"], yi, xerr=[[f["b p_max"] - f["inf p_max"]], [f["sup p_max"] - f["b p_max"]]],
                   fmt="none", ecolor=GRY, elinewidth=1.2, capsize=3)
        a.plot(f["b p_max"], yi, "o", ms=6.5, color=ACC if f["p p_max"] < .05 else INK)
        b.barh(yi, f["r crudo"], color=GRY, height=.6)
        b.text(f["r crudo"] + .01, yi, coma(f["r crudo"], 2), va="center", fontsize=8)
    a.axvline(0, color=GRY, lw=.9)
    a.set_yticks(y, [NOMBRES[d] for d in ORDEN], fontsize=9)
    a.set_xlabel("cambio en |error del probe| por cada desvío estándar de p_max")
    a.set_title("a   Confianza de la respuesta (p_max)", loc="left")
    b.set_xlim(0, .62)
    b.set_xlabel("r (error del probe, error de la respuesta)")
    b.set_title("b   ¿Se equivocan para el mismo lado?", loc="left")
    for ax in (a, b):
        eje_con_coma(ax)
    fig.text(0.0, -0.04, "a: MCO con errores estándar robustos (HC3), coeficiente ± IC 95 %, controlando M, M², DE y "
             "ambigüedad; ninguno significativo.\nb: correlación de Pearson entre los errores con signo; todas con "
             "p < 0,001. Prompt de Glasgow, test n = 1.111.", fontsize=7.5, color="#5A6570", va="top")
    fig.tight_layout()
    return guardar(fig, "h2_confianza_y_error_compartido")


def tabla_techo(cv):
    """% del techo y % del error que es ruido humano, con la capa elegida por CV."""
    # El techo de R² (1 − media(DE²/N) / Var(M)) depende solo de los datos humanos;
    # lo calcula analisis_9_dimensiones.ipynb. Acá se recalcula la proporción con la capa de CV.
    t = pd.read_csv(A9 / "tabla_techo_ruido_9dim_2prompts.csv")
    g = t[t.prompt == "original"].set_index("dim")
    se2 = g["% MSE que es ruido humano"] / 100 * cv.loc[g.index, "mse_capa_test"]   # promedio de DE²/N en test
    out = pd.DataFrame({"capa_cv": cv.capa_cv, "R2_test": cv.r2_test, "R2_techo": g.R2_techo,
                        "pct_techo": 100 * cv.r2_test / g.R2_techo,
                        "pct_error_ruido": 100 * se2 / cv.mse_test})
    base = t[t.prompt == "contextless"].set_index("dim")
    out["R2_test_base"] = base.R2_test
    out["pct_techo_base"] = base["% del techo"]
    out.loc[ORDEN].round(4).to_csv(A9 / "tabla_techo_ruido_capa_cv.csv")
    return out.loc[ORDEN]


def fig_techo(tt):
    """a: R² de test con cada prompt y techo de ruido; b: qué porcentaje del techo alcanza el probe."""
    orden = tt.sort_values("pct_techo").index
    y = np.arange(len(orden))
    h = .38
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True)
    a.barh(y + h / 2, tt.loc[orden, "R2_test"], h, color=ACC, label=P_GLASGOW)
    a.barh(y - h / 2, tt.loc[orden, "R2_test_base"], h, color=BLUE, label=P_BASE)
    a.scatter(tt.loc[orden, "R2_techo"], y, marker="|", s=380, lw=2.2, color=INK, label="techo de ruido", zorder=3)
    a.set_xlim(.5, 1)
    a.set_yticks(y, [NOMBRES[d] for d in orden], fontsize=9)
    a.set_xlabel("R² de test")
    a.set_title("a   R² del probe y techo de ruido", loc="left")
    b.barh(y + h / 2, tt.loc[orden, "pct_techo"], h, color=ACC)
    b.barh(y - h / 2, tt.loc[orden, "pct_techo_base"], h, color=BLUE)
    for yi, d in zip(y, orden):
        b.text(tt.loc[d, "pct_techo"] + .5, yi + h / 2, f"{tt.loc[d, 'pct_techo']:.0f}", va="center", fontsize=7.5)
        b.text(tt.loc[d, "pct_techo_base"] + .5, yi - h / 2, f"{tt.loc[d, 'pct_techo_base']:.0f}", va="center", fontsize=7.5)
    b.set_xlim(50, 100)
    b.set_xlabel("% del R² alcanzable")
    b.set_title("b   Qué parte del techo alcanza", loc="left")
    eje_con_coma(a)
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=8.5)
    fig.tight_layout()
    return guardar(fig, "techo_de_ruido")


def fig_cv_lambda():
    """Valencia: R² medio de CV contra λ en algunas capas; el punto marca el λ elegido.
    Necesita ridge_modelos_VAL.npz (guarda el R² de CV para cada λ), que no está en el repo."""
    m = np.load(GLASGOW / "VAL" / "ridge" / "ridge_modelos_VAL.npz")
    cv, alphas = m["cv_r2"], m["alphas"]
    capas = [0, 5, 10, 20, 30, 34]
    colores = plt.cm.viridis(np.linspace(0, .9, len(capas)))
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for c, i in zip(colores, capas):
        ax.plot(alphas, cv[i], color=c, lw=1.6, label=f"capa {i}")
        j = cv[i].argmax()
        ax.plot(alphas[j], cv[i, j], "o", ms=6, color=c, mec="white", mew=1.1, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("λ (escala logarítmica)")
    ax.set_ylabel("R² promedio de validación cruzada")
    ax.set_title("Valencia: elección de λ en cada capa (punto = λ elegido)", loc="left")
    ax.text(1.3, ax.get_ylim()[0] + .01, "← menos sesgo, más varianza", fontsize=7.5, color="#5A6570")
    ax.text(alphas[-1] / 1.3, ax.get_ylim()[0] + .01, "más sesgo, menos varianza →", fontsize=7.5,
            color="#5A6570", ha="right")
    ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    eje_con_coma(ax, "y")
    return guardar(fig, "cv_r2_vs_lambda_valencia")


def fig_residuo_vs_M(cv):
    """Valencia: residuo contra la media humana M en el test. Compara la pendiente ajustada con
    −(1 − R²), la que se espera por regresión a la media. Necesita los errores de test por palabra."""
    d = pd.read_csv(GLASGOW / "VAL" / "ridge" / f"errores_test_VAL_capa{cv.loc['VAL', 'capa_cv']}.csv")
    M, e = d.humanos_M.values, d.error.values
    r2 = cv.loc["VAL", "r2_test"]
    pend = np.polyfit(M, e, 1)
    xx = np.linspace(M.min(), M.max(), 50)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.scatter(M, e, s=6, color=BLUE, alpha=.35, lw=0, rasterized=True)
    ax.axhline(0, color=GRY, lw=.8, ls="--")
    ax.plot(xx, np.polyval(pend, xx), color=ACC, lw=2, label=f"recta ajustada: pendiente {coma(pend[0], 2)}")
    ax.plot(xx, -(1 - r2) * (xx - M.mean()) + e.mean(), color=INK, lw=1.2, ls=":",
            label=f"−(1 − R²) = {coma(-(1 - r2), 2)}")
    ax.set_xlabel("Media humana de valencia (M)")
    ax.set_ylabel("Residuo (predicción − M)")
    ax.set_title("Regresión a la media: el probe achica los extremos", loc="left")
    ax.legend(fontsize=8, loc="upper right")
    eje_con_coma(ax, "y")
    return guardar(fig, "residuo_vs_M_valencia")


def fig_split():
    """Esquema de la partición: 80% entrenamiento (con 5 folds de CV) y 20% test."""
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")

    def caja(x, y, w, h, color, texto, tc="white", fs=8.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8",
                                    fc=color, ec="white", lw=1.2))
        ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center", color=tc, fontsize=fs)

    caja(0, 21, 100, 7, INK, "5.553 palabras de las normas de Glasgow")
    caja(0, 11, 79.4, 7, BLUE, "Entrenamiento: 4.442 (80 %)")
    caja(80.6, 11, 19.4, 7, ACC, "Test\n1.111 (20 %)")
    for k in range(5):
        x = k * 15.88
        caja(x + .3, 1, 15.3, 7, "#B9C7D6" if k else "#F2B8D0",
             "validación" if k == 0 else f"fold {k + 1}", tc=INK, fs=8)
    ax.text(90.3, 4.5, "se usa una sola vez,\nal final", ha="center", va="center", fontsize=7.5, color=ACC)
    ax.text(0, -2.5, "Para cada λ: se entrena en 4 folds y se mide el R² en el quinto, rotando; "
            "se promedian los 5 R².", fontsize=7.5, color="#5A6570")
    return guardar(fig, "esquema_split")


if __name__ == "__main__":
    # 1. Capa elegida por CV en cada propiedad y tabla del techo de ruido con esa capa
    cv = capas_por_cv()
    cv.round(4).to_csv(A9 / "capa_por_cv_glasgow.csv")
    print(cv[["capa_test", "r2_test_max", "capa_cv", "r2_test"]].round(3).to_string())
    tt = tabla_techo(cv)
    print(tt.round(1).to_string())
    # 2. Figuras. Las que leen datos por palabra o modelos .npz necesitan GLASGOW_PILOTO.
    hay_datos = (GLASGOW / "VAL" / "ridge").exists()
    if not hay_datos:
        print(f"Aviso: no encontré {GLASGOW}; salteo residuo_vs_M_valencia y cv_r2_vs_lambda_valencia "
              "(ver GLASGOW_PILOTO en el README).")
    for f in (fig_r2_por_capa, fig_valencia) + ((fig_residuo_vs_M,) if hay_datos else ()):
        print(f(cv))
    print(fig_techo(tt))
    for f in (fig_prompts, fig_h2) + ((fig_cv_lambda,) if hay_datos else ()) + (fig_split,):
        print(f())
