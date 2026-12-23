# Probe lineal sobre Gemma 3 4B: ¿se pueden leer las normas de Glasgow en sus capas?

Trabajo final de **Enfoque Estadístico del Aprendizaje** (Maestría en Data Mining, UBA, 2026).
Autores: Fernando Steeb y Ailín Glagovsky.

| | |
|---|---|
| **Videos** | [COMPLETAR: link a la carpeta de Drive con los 5 videos. La cátedra después los publica en YouTube.] |
| **Contacto** | [COMPLETAR: correo] |
| **Diapositivas** | [docs/diapositivas_probe_lineal.pdf](docs/diapositivas_probe_lineal.pdf) (38 diapositivas) |

El trabajo retoma un proyecto que hizo el Grupo 4 en la escuela Tokenpalooza (CICADA, Udelar, noviembre de 2026) y lo mira con las herramientas de la materia: regresión ridge, validación cruzada, diagnóstico de residuos y errores estándar robustos. Más abajo está el detalle de qué es del grupo y qué agregamos acá.

## Los videos

Son 5 videos, 35:28 en total. El link está arriba de todo.

| # | Video | Duración |
|---|---|---|
| 1 | Introducción y pregunta | 7:30 |
| 2 | Los datos: de una palabra a un vector | 4:02 |
| 3 | Probe lineal: regresión ridge por capa | 8:33 |
| 4 | Diagnóstico de residuos | 8:10 |
| 5 | Resumen, conclusiones y limitaciones | 7:13 |

Las diapositivas de los cinco videos están en [docs/diapositivas_probe_lineal.pdf](docs/diapositivas_probe_lineal.pdf).

## Pregunta

A partir de lo que pasa adentro de un modelo de lenguaje, ¿se pueden predecir con un modelo lineal las propiedades que las personas les asignan a las palabras? ¿Cuáles, y en qué capa funciona mejor? Y cuando ese modelo lineal se equivoca, ¿se equivoca más en las palabras en las que las personas no se ponen de acuerdo, o en las que el propio modelo de lenguaje duda de su respuesta?

Es un problema de regresión (la respuesta es la calificación media de cada palabra) con un objetivo más explicativo que predictivo: usamos la capacidad predictiva del modelo lineal como evidencia de que la información está en las activaciones, y los residuos para entender dónde falla. A ese modelo lineal entrenado sobre las activaciones se lo suele llamar *probe*.

## Hipótesis

- **H1.** Las propiedades son decodificables linealmente, con el mejor ajuste en las capas intermedias.
- **H2.** El error del probe por palabra se asocia con la incertidumbre de la respuesta verbal del LLM.
- **H3.** El error del probe se asocia con el desacuerdo humano (DE de las calificaciones), más allá del ruido de medir la media con ~30 personas.

## Datos

Usamos las **normas de Glasgow**: 5.553 palabras en inglés calificadas por personas en nueve propiedades (valencia, activación, dominancia, concretitud, imaginabilidad, tamaño, familiaridad, edad de adquisición y asociación de género). Cada palabra la calificaron unas 30 personas, y para cada propiedad hay media, desvío estándar y cantidad de evaluadores. Las palabras ambiguas aparecen una vez por sentido, por ejemplo «nail (finger)» y «nail (hammer)».

> Scott, G. G., Keitel, A., Becirspahic, M., Yao, B. y Sereno, S. C. (2019). The Glasgow Norms: Ratings of 5,500 words on nine scales. *Behavior Research Methods, 51*, 1258–1270. https://doi.org/10.3758/s13428-018-1099-3

**El CSV de las normas no está en este repositorio.** Se descarga del material suplementario del artículo (archivo `13428_2018_1099_MOESM2_ESM.csv`, en la página del DOI). Por el mismo motivo tampoco subimos las tablas por palabra que derivamos de él (las calificaciones humanas, las predicciones del probe y la respuesta de Gemma palabra por palabra). Lo que sí está es la partición train/test (`datos/glasgow_piloto/splits/glasgow_split_aleatorio_seed42.csv`), que tiene solo las palabras y a qué lado quedó cada una.

## Modelo y método

**Modelo de lenguaje.** Gemma 3 4B en su versión instruct (`unsloth/gemma-3-4b-it`, una copia de los pesos de `google/gemma-3-4b-it`), con `transformers` 5.22.1.

**Predictores.** Le dimos a Gemma cada palabra dentro de un prompt y guardamos el vector de activaciones del **último token de la palabra** (incluida la aclaración entre paréntesis de las palabras ambiguas) en las 35 posiciones de la pila: la capa 0 (embeddings) y las 34 capas del transformer. Cada vector tiene 2.560 números, así que para cada capa la matriz de diseño es de 5.553 × 2.560. Usamos dos prompts:

- **Prompt de Glasgow:** la misma consigna que recibieron las personas, que nombra la propiedad y explica la escala, con la palabra al final y el pedido de contestar con un número. Hay una corrida por propiedad.
- **Prompt base:** «What is the meaning of the word X?», sin nombrar ninguna propiedad. Las activaciones son las mismas para las nueve.

El texto exacto de cada prompt está en los `info.json` de `resultados/`.

**Respuesta verbal del modelo.** Con el prompt de Glasgow, en la misma pasada leímos la probabilidad que Gemma le asigna a cada número de la escala como primer token de la respuesta. De ahí salen su respuesta esperada E = Σ k·p_k y su confianza p_max (la probabilidad del número más probable).

**Probe: ridge por capa.** Para cada propiedad y cada capa:

1. Partición aleatoria 80/20 con semilla 42: 4.442 palabras de entrenamiento y 1.111 de test. Es la misma para todas las propiedades y los dos prompts.
2. Estandarización de las 2.560 variables con la media y el desvío del entrenamiento.
3. Elección de λ (α en el código) por validación cruzada de 5 folds dentro del entrenamiento, en una grilla de 25 valores en `logspace(0, 6)` (de 1 a 1.000.000), con el criterio de máximo R² medio de CV. El intercepto no se penaliza.
4. Reajuste con todo el entrenamiento y el λ elegido, y evaluación una sola vez en el test.

La capa de cada propiedad se elige por R² de validación cruzada. Los análisis de residuos usan la capa de mayor R² de test, que coincide con la de CV en valencia y dominancia y está a 1–3 capas en el resto (`resultados/palabra_completa_ultimo_token/analisis_9dim/capa_por_cv_glasgow.csv`).

**Residuos.** En las 1.111 palabras de test, residuo = predicción − media humana. Para H2 y H3 regresamos el |residuo| por MCO con errores estándar robustos (HC3), controlando por la media humana M, M² y si la palabra es ambigua. El ruido de la media humana se mide con su varianza muestral DE²/N, que define también un techo de R² alcanzable.

## Estructura del repositorio

```
repo_github/
├── README.md
├── requirements.txt
├── codigo/
│   ├── extraccion_y_ridge/
│   │   ├── sofiallav2.ipynb               ridge por capa (Colab, GPU)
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

## Cómo correr el código

Todo está en Python. La consigna pedía R, pero **la cátedra nos autorizó a usar Python** porque el código del proyecto original ya estaba escrito en ese lenguaje.

```bash
pip install -r requirements.txt
```

### La carpeta de datos (`GLASGOW_PILOTO`)

Los notebooks y algunos scripts leen datos que no están en el repo: las activaciones (unos 12 GB en total), los modelos ridge guardados (`.npz`) y las tablas por palabra. Todos los buscan en una carpeta que se define con la variable de entorno `GLASGOW_PILOTO`. Si no está definida, usan `datos/glasgow_piloto/` dentro del repo, que es donde ya está la partición. La estructura esperada es:

```
glasgow_piloto/
├── splits/glasgow_split_aleatorio_seed42.csv
└── resultados_completo/
    ├── palabra_completa_ultimo_token/       prompt de Glasgow
    │   └── VAL/, AROU/, ..., GEND/
    │       ├── tabla.csv                    palabra, medias humanas (humanos_M, humanos_SD, humanos_N)
    │       │                                y respuesta de Gemma (p_1 ... p_9)
    │       ├── activaciones_ultimo.npy      palabras × 35 capas × 2.560
    │       └── ridge/                       lo que genera sofiallav2.ipynb
    └── significado_palabra/                 prompt base
        ├── tabla.csv
        ├── activaciones_ultimo.npy
        └── ridge/ridge_predicciones_test.npz
```

Para definirla:

```bash
# Linux o macOS
export GLASGOW_PILOTO=/ruta/a/glasgow_piloto
# Windows (PowerShell)
$env:GLASGOW_PILOTO = "D:\ruta\a\glasgow_piloto"
```

En Colab, antes de correr un notebook, montar Drive y poner `os.environ["GLASGOW_PILOTO"] = "/content/drive/MyDrive/<carpeta>"`. Si necesitás esos datos para reproducir el trabajo, escribinos al correo de contacto (arriba de todo).

### Qué corre con qué

| Paso | Archivo | Necesita `GLASGOW_PILOTO` | Qué produce |
|---|---|---|---|
| Ridge por capa | `codigo/extraccion_y_ridge/sofiallav2.ipynb` | sí (activaciones), y GPU | R² por capa, modelos `.npz`, errores de test por palabra |
| Fuga por palabras ambiguas | `python codigo/extraccion_y_ridge/fuga_palabras_ambiguas.py` | sí (activaciones del prompt base, ~2 GB de RAM) | `resultados/significado_palabra/fuga/` |
| Residuos vs. respuesta de Gemma (H2) | `codigo/analisis_residuos/residuos_vs_output*.ipynb`, `analisis_9_dimensiones.ipynb` | sí (tablas por palabra) | tablas y figuras dentro de `GLASGOW_PILOTO` |
| Residuos vs. desacuerdo humano (H3) | `codigo/analisis_residuos/residuos_vs_SD_techo_ruido.ipynb`, `analisis_9_dimensiones.ipynb` | sí | ídem |
| Error compartido sin el ruido de M | `python codigo/analisis_residuos/error_compartido_ruido.py` | sí | `resultados/.../analisis_9dim/error_compartido_ruido.csv` |
| Figuras de los videos | `python codigo/figuras_castellano/figuras_diapositivas.py` | no, salvo dos figuras (curva de CV contra λ y residuo contra M) | `figuras/` y dos tablas en `resultados/.../analisis_9dim/` |
| Figuras de H3 | `python codigo/figuras_castellano/h3_desacuerdo.py` | no | `figuras/h3_*.png` |

`sofiallav2.ipynb` se corre una vez por propiedad: se cambia `DIMENSION` en la celda de configuración y se ejecuta todo. Usa la partición guardada en `splits/`, así que todas las propiedades comparten las mismas palabras de test y los mismos folds. Los notebooks de análisis no reentrenan nada: leen los errores de test que guardó `sofiallav2.ipynb`.

Como chequeo, `fuga_palabras_ambiguas.py` repite el ridge del prompt base con la partición aleatoria y reproduce el R² que obtuvo el grupo (diferencia máxima del orden de 1e-15), y `error_compartido_ruido.py` reproduce exactamente la tabla guardada en `resultados/`.

## Créditos

El proyecto original es del **Grupo 4 de Tokenpalooza**, la Tercera Escuela CICADA (Centro Interdisciplinario en Ciencia de Datos y Aprendizaje Automático, Universidad de la República, Uruguay), noviembre de 2026, dentro de la tarea «Direcciones lineales» (https://github.com/CicadaUY/tokenpalooza). Integrantes: Fernando Steeb, Lucía Fernández, Sofía Llavayol, Martín Dutra, Elisa Novell y Sofía Martinelli.

**Del grupo (Tokenpalooza):**

- la extracción de activaciones y de la respuesta de Gemma con los dos prompts;
- el ridge por capa con los dos prompts (`sofiallav2.ipynb` es el del prompt de Glasgow), el control con etiquetas permutadas y el bootstrap;
- los análisis de residuos de `codigo/analisis_residuos/` (todos los notebooks, `residuos_vs_output.py`, `figura_residuo_vs_SD.py` y `figuras_resultados.py`) y las tablas que producen;
- el análisis exploratorio de palabras de Martín Dutra y Elisa Novell, que se muestra en los videos.

**Agregado en el trabajo de EEA (diciembre de 2026):**

- el control de fuga por palabras ambiguas (`fuga_palabras_ambiguas.py`), que compara la partición aleatoria con una agrupada por palabra base;
- la corrección del error compartido por el ruido de la media humana (`error_compartido_ruido.py`);
- la elección de la capa por R² de validación cruzada en lugar del de test (`capa_por_cv_glasgow.csv`, `tabla_techo_ruido_capa_cv.csv`);
- H3 en puntos de la escala comparada con lo esperable solo por ruido (`tabla_residuo_vs_SD_mecanico_puntos.csv`);
- las figuras en castellano (`codigo/figuras_castellano/`);
- en el código del grupo, las rutas de datos (ahora con `GLASGOW_PILOTO`) y comentarios. La lógica de los análisis no cambió.

## Referencias

- Scott, G. G., Keitel, A., Becirspahic, M., Yao, B. y Sereno, S. C. (2019). The Glasgow Norms: Ratings of 5,500 words on nine scales. *Behavior Research Methods, 51*, 1258–1270. https://doi.org/10.3758/s13428-018-1099-3
- Gemma Team. (2025). *Gemma 3 technical report*. arXiv:2503.19786.
- Hoerl, A. E. y Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67.
- Hastie, T., Tibshirani, R. y Friedman, J. (2009). *The elements of statistical learning* (2.ª ed.). Springer. §3.4.1, §7.3 y §7.10.
- MacKinnon, J. G. y White, H. (1985). Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties. *Journal of Econometrics, 29*(3), 305–325.
- Alain, G. y Bengio, Y. (2017). Understanding intermediate layers using linear classifier probes. arXiv:1610.01644.
- Hewitt, J. y Liang, P. (2019). Designing and interpreting probes with control tasks. *EMNLP-IJCNLP 2019*, 2733–2743.
- CICADA (2026). *Tokenpalooza: Tercera Escuela CICADA*, tarea «Direcciones lineales». https://github.com/CicadaUY/tokenpalooza
