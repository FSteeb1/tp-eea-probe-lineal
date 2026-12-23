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
tp-eea-probe-lineal/
├── README.md
├── requirements.txt
├── codigo/
│   ├── 1_probe_ridge/
│   │   ├── 01_ridge_por_capa.ipynb                          ridge por capa (Colab, GPU)
│   │   └── 02_control_fuga_palabras_ambiguas.py             control de fuga por palabras ambiguas
│   ├── 2_analisis_residuos/
│   │   ├── 03_h2_residuos_vs_respuesta_valencia.ipynb       H2 en valencia (también como .py)
│   │   ├── 04_h2_residuos_vs_respuesta_3_propiedades.ipynb  H2 en valencia, dominancia y género
│   │   ├── 05_h3_residuos_vs_desacuerdo_y_techo.ipynb       H3 y techo de ruido, tres propiedades
│   │   ├── 06_probe_cuando_gemma_erra.ipynb                 el probe cuando la respuesta de Gemma falla
│   │   ├── 07_residuos_9_propiedades.ipynb                  todo lo anterior en las nueve propiedades
│   │   ├── 08_error_compartido_sin_ruido.py                 error compartido descontando el ruido de M
│   │   ├── figuras_ingles_residuo_vs_de.py                  figura en inglés
│   │   └── figuras_ingles_resultados.py                     figuras en inglés
│   └── 3_figuras_videos/
│       ├── estilo.py                                        rutas y estilo comunes
│       ├── figuras_diapositivas.py                          figuras de los videos
│       └── figuras_h3_desacuerdo.py                         figuras de H3, en puntos de la escala
├── docs/
│   └── diapositivas_probe_lineal.pdf                        diapositivas de los videos
├── datos/glasgow_piloto/splits/
│   └── glasgow_split_aleatorio_seed42.csv                   partición train/test y folds
├── resultados/                                              tablas agregadas (sin datos por palabra)
│   ├── palabra_completa_ultimo_token/                       prompt de Glasgow: R² por capa y análisis de residuos
│   └── significado_palabra/                                 prompt base: R² por capa, permutaciones y fuga
└── figuras/                                                 las figuras de los videos (PNG)
```

El número al principio de cada notebook o script indica el orden en que se corre: cada uno usa lo que guardaron los anteriores. Los scripts que empiezan con `figuras_` no calculan nada nuevo, solo dibujan a partir de tablas ya guardadas, y `estilo.py` es un módulo que importan los otros dos de su carpeta.

## Cómo reproducir los resultados

Todo está en Python.

```bash
pip install -r requirements.txt
```

**Datos.** Las calificaciones humanas son las normas de Glasgow: Scott, G. G., Keitel, A., Becirspahic, M., Yao, B. y Sereno, S. C. (2019). The Glasgow Norms: Ratings of 5,500 words on nine scales. *Behavior Research Methods, 51*, 1258–1270. https://doi.org/10.3758/s13428-018-1099-3 (el CSV está en el material suplementario). El modelo de lenguaje es Gemma 3 4B instruct (`unsloth/gemma-3-4b-it`).

**Carpeta de datos.** Los notebooks y scripts leen las activaciones, las tablas por palabra y los modelos ridge de una carpeta que se indica con la variable de entorno `GLASGOW_PILOTO`:

```bash
export GLASGOW_PILOTO=/ruta/a/glasgow_piloto          # Linux o macOS
$env:GLASGOW_PILOTO = "D:\ruta\a\glasgow_piloto"     # Windows (PowerShell)
```

En Colab, después de montar Drive: `os.environ["GLASGOW_PILOTO"] = "/content/drive/MyDrive/<carpeta>"`. La estructura que esperan es:

```
glasgow_piloto/
├── splits/glasgow_split_aleatorio_seed42.csv      partición train/test y folds
└── resultados_completo/
    ├── palabra_completa_ultimo_token/             prompt de Glasgow
    │   └── VAL/, AROU/, ..., GEND/
    │       ├── tabla.csv                          palabra, medias humanas (humanos_M, humanos_SD, humanos_N)
    │       │                                      y respuesta de Gemma (p_1 ... p_9)
    │       ├── activaciones_ultimo.npy            palabras × 35 capas × 2.560
    │       └── ridge/                             lo que guarda 01_ridge_por_capa.ipynb
    └── significado_palabra/                       prompt base («What is the meaning of the word X?»)
        ├── tabla.csv
        ├── activaciones_ultimo.npy
        └── ridge/ridge_predicciones_test.npz
```

**Orden.** Se corre en el orden de la numeración. `01_ridge_por_capa.ipynb` se corre una vez por propiedad, cambiando `DIMENSION` en la celda de configuración; conviene correrlo con GPU. Los demás no reentrenan: leen lo que guardó el 01. Las figuras de los videos se generan con `python codigo/3_figuras_videos/figuras_diapositivas.py` y `python codigo/3_figuras_videos/figuras_h3_desacuerdo.py`, que leen las tablas de `resultados/` (dos figuras usan además la carpeta de datos).
