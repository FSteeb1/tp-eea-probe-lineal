# Probe lineal sobre Gemma 3 4B: ¿se pueden leer las normas de Glasgow en sus capas?

Trabajo final de **Enfoque Estadístico del Aprendizaje** (Maestría en Data Mining, UBA, 2026).
Autores: Fernando Steeb y Ailín Glagovsky.

| | |
|---|---|
| **Diapositivas** | [docs/diapositivas_probe_lineal.pdf](docs/diapositivas_probe_lineal.pdf) (38 diapositivas) |

## Los videos

Son 5 videos. 

| # | Video | Duración |
|---|---|---|
| 1 | Introducción y pregunta | 7:30 |
| 2 | Los datos: de una palabra a un vector | 4:02 |
| 3 | Probe lineal: regresión ridge por capa | 8:33 |
| 4 | Diagnóstico de residuos | 8:10 |
| 5 | Resumen, conclusiones y limitaciones | 7:13 |
| - | Duración total | 35:28 |

Las diapositivas de los cinco videos están en [docs/diapositivas_probe_lineal.pdf](docs/diapositivas_probe_lineal.pdf).

## Estructura del repositorio

```
repo_github/
├── README.md
├── requirements.txt
├── codigo/
│   ├── extraccion_y_ridge/
│   │   ├── .ipynb               ridge por capa (Colab, GPU)
│   │   └── fuga_palabras_ambiguas.py      control de fuga por palabras ambiguas
│   ├── analisis_residuos/
│   │   ├── residuos_vs_output.ipynb       H2 en valencia (también como .py)
│   │   ├── residuos_vs_output_3dim.ipynb  H2 en valencia, dominancia y género
│   │   ├── residuos_vs_SD_techo_ruido.ipynb   H3 y techo de ruido, tres propiedades
│   │   ├── aciertos_vs_errores_output.ipynb   el probe cuando la respuesta de Gemma falla
│   │   ├── analisis_9_dimensiones.ipynb   todo lo anterior en las nueve propiedades
│   │   ├── error_compartido_ruido.py      error compartido descontando el ruido de M
│   │   ├── figura_residuo_vs_SD.py        figura del grupo (inglés)
│   │   └── figuras_resultados.py          figuras del grupo (inglés)
│   └── figuras_castellano/
│       ├── estilo.py                      rutas y estilo comunes
│       ├── figuras_diapositivas.py        figuras de los videos
│       └── h3_desacuerdo.py               figuras de H3, en puntos de la escala
├── docs/
│   └── diapositivas_probe_lineal.pdf      diapositivas de los videos
├── datos/glasgow_piloto/splits/
│   └── glasgow_split_aleatorio_seed42.csv partición train/test y folds
├── resultados/                            tablas agregadas (sin datos por palabra)
│   ├── palabra_completa_ultimo_token/     prompt de Glasgow: R² por capa y análisis de residuos
│   └── significado_palabra/               prompt base: R² por capa, permutaciones y fuga
└── figuras/                               las figuras de los videos (PNG)
```
