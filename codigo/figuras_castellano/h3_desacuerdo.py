"""H3: |error del probe| contra la DE humana, en puntos de la escala.

Lee dos tablas ya calculadas (prompt de Glasgow, mejor capa, test n = 1.111):
- tabla_residuo_vs_SD_ols_puntos.csv: MCO del |error| sobre DE (en puntos) + M + M² + ambigüedad, HC3.
- tabla_residuo_vs_SD_mecanico.csv: pendiente esperada solo por el ruido de la media humana
  (simulación), en unidades de DE estandarizada, igual que tabla_residuo_vs_SD_ols.csv.

Pasar de DE estandarizada a puntos es dividir por el desvío de la DE en el test. Ese desvío
sale de las dos tablas observadas (b_z / b_puntos), que son la misma regresión: mismos p-valores.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from estilo import A9, ORDEN, NOMBRES, INK, ACC, GRY, BLUE, eje_con_coma, guardar

# Coeficiente de la DE (b), IC 95% (lo, hi) y p-valor por propiedad, en puntos y en DE estandarizada,
# y pendiente esperada solo por ruido (b_mecanico), en DE estandarizada
pts = pd.read_csv(A9 / "tabla_residuo_vs_SD_ols_puntos.csv").set_index("dim")
z = pd.read_csv(A9 / "tabla_residuo_vs_SD_ols.csv").set_index("dim")
mec = pd.read_csv(A9 / "tabla_residuo_vs_SD_mecanico.csv").set_index("dim")

if not np.allclose(pts.p, z.p, rtol=1e-6):
    raise ValueError("Las tablas en puntos y en DE estandarizada no son la misma regresión")
desvio_DE = z.b / pts.b                              # desvío de la DE en el test, por propiedad
mec_pts = mec[["b_mecanico", "lo", "hi"]].div(desvio_DE, axis=0)
pts["esperado"] = mec_pts.b_mecanico
pts["mas_alla"] = pts.lo > pts.esperado               # el IC del observado deja afuera la ✕

PIE = ("MCO con errores estándar robustos (HC3): coeficiente ± IC 95 %, controlando M, M² y ambigüedad.\n"
       "Prompt de Glasgow, mejor capa, test n = 1.111.")


def panel(ax, con_cruz):
    """Un punto por propiedad con su IC 95% (rosa si p < 0,05); con con_cruz, la ✕ marca lo esperable por ruido."""
    y =np.arange(len(ORDEN))[::-1]
    for yi, d in zip(y, ORDEN):
        f = pts.loc[d]
        ax.errorbar(f.b, yi, xerr=[[f.b - f.lo], [f.hi - f.b]], fmt="none", ecolor=GRY,
                    elinewidth=1.2, capsize=3, zorder=1)
        ax.plot(f.b, yi, "o", ms=7, color=ACC if f.p < .05 else INK, zorder=3)
        if con_cruz:
            ax.plot(f.esperado, yi, "x", ms=9, mew=2.2, color=BLUE, zorder=4)
    ax.axvline(0, color=GRY, lw=.9, zorder=0)
    ax.set_yticks(y, [NOMBRES[d] for d in ORDEN], fontsize=9.5)
    ax.set_xlabel("aumento del |error del probe| por cada punto más de DE humana")
    ax.set_title("Desacuerdo humano (DE)", loc="left", fontsize=10.5)
    eje_con_coma(ax)


def figura(con_cruz, nombre):
    """Arma la figura completa (panel, leyenda y pie) y la guarda con el nombre dado."""
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    panel(ax, con_cruz)
    marcas = [Line2D([], [], ls="", marker="o", ms=7, color=ACC, label="observado, p < 0,05"),
              Line2D([], [], ls="", marker="o", ms=7, color=INK, label="observado, no significativo")]
    if con_cruz:
        marcas.append(Line2D([], [], ls="", marker="x", ms=9, mew=2.2, color=BLUE,
                             label="esperado solo por el ruido de la media"))
    fig.legend(handles=marcas, loc="lower center", ncol=len(marcas), bbox_to_anchor=(0.5, -0.05),
               fontsize=8.5, handletextpad=.3, columnspacing=1.4)
    fig.text(0.02, -0.09, PIE, fontsize=7.5, color="#5A6570", ha="left", va="top")
    return guardar(fig, nombre)


if __name__ == "__main__":
    # Dos versiones: sin la ✕ (para presentar H3) y con la ✕ (para compararla con el ruido)
    figura(False, "h3_error_vs_DE_puntos")
    figura(True, "h3_error_vs_DE_puntos_ruido")
    salida = pts.assign(esperado_lo=mec_pts.lo, esperado_hi=mec_pts.hi, desvio_DE=desvio_DE)
    salida.round(4).to_csv(A9 / "tabla_residuo_vs_SD_mecanico_puntos.csv")
    print(salida[["b", "lo", "hi", "p", "esperado", "mas_alla", "desvio_DE"]].round(3).to_string())
