"""Estilo común y rutas para las figuras en castellano del video. No entrena nada: lee CSV ya guardados."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                                   # sin ventana: solo guarda los archivos
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# ---------- Rutas ----------
RAIZ = Path(__file__).resolve().parents[2]              # raíz del repositorio
RES = RAIZ / "resultados"                               # tablas agregadas incluidas en el repo
A9 = RES / "palabra_completa_ultimo_token" / "analisis_9dim"
# Datos por palabra y modelos .npz del grupo (no están en el repo): variable de entorno
# GLASGOW_PILOTO (ver el README); por defecto, datos/glasgow_piloto dentro del repo.
GRUPO = Path(os.environ.get("GLASGOW_PILOTO", RAIZ / "datos" / "glasgow_piloto")) / "resultados_completo"
SALIDA = RAIZ / "figuras"                               # acá quedan los PNG y PDF
SALIDA.mkdir(parents=True, exist_ok=True)

# Colores: tinta, acento (rosa), gris y azul
INK, ACC, GRY, BLUE = "#1B1B1B", "#B4005A", "#8C96A0", "#1F4E79"

# Orden y nombres en castellano de las nueve propiedades de Glasgow
ORDEN = ["VAL", "AROU", "DOM", "GEND", "CNC", "FAM", "SIZE", "IMAG", "AOA"]
NOMBRES = {"VAL": "Valencia", "AROU": "Activación", "DOM": "Dominancia",
           "GEND": "Asociación de género", "CNC": "Concretitud", "FAM": "Familiaridad",
           "SIZE": "Tamaño semántico", "IMAG": "Imaginabilidad", "AOA": "Edad de adquisición"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 8, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})


def coma(x, decimales=None):
    """Número con coma decimal y punto de miles (1.111; 0,16)."""
    s = f"{x:,.{decimales}f}" if decimales is not None else f"{x:,}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".").replace("-", "−")


def eje_con_coma(ax, eje="x"):
    """Rótulos del eje con coma decimal y signo menos tipográfico."""
    fmt = FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−").replace(".", ","))
    (ax.xaxis if eje == "x" else ax.yaxis).set_major_formatter(fmt)


def p_texto(p):
    """p-valor como texto, con coma decimal."""
    return "p < 0,001" if p < .001 else f"p = {coma(p, 3)}"


def guardar(fig, nombre):
    """Guarda la figura en PNG y PDF dentro de SALIDA, la cierra y devuelve la ruta del PNG."""
    for ext in ("png", "pdf"):
        fig.savefig(SALIDA / f"{nombre}.{ext}")
    plt.close(fig)
    return SALIDA / f"{nombre}.png"
