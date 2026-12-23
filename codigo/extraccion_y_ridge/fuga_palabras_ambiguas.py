"""Fuga por palabras ambiguas: ¿cuánto cambia el R² si las acepciones de una misma palabra
(misma palabra_base) van todas a train o todas a test?

Prompt base ("what is the meaning of the word: {word}"): las activaciones no dependen de la
propiedad, así que un solo archivo sirve para las nueve. Repite el ridge de sofiallav2.ipynb
(StandardScaler en train, 25 alphas en logspace(0, 6), CV de 5 folds, alpha por máximo R² medio
de CV) con dos particiones:
  - aleatorio: la del grupo (splits/glasgow_split_aleatorio_seed42.csv). Sirve de control:
    tiene que reproducir ridge_r2_por_capa.csv.
  - agrupado: crear_split(modo="agrupado") de sofiallav2.ipynb, misma semilla.

Ridge por autovalores: con G = Xc'Xc = V diag(w) V', beta(alpha) = V diag(1/(w+alpha)) V'Xc'y,
así que una descomposición por ajuste alcanza para los 25 alphas y las 9 propiedades.

Uso: python fuga_palabras_ambiguas.py [ruta_local_de_activaciones.npy]
Necesita ~2 GB de RAM libre para las activaciones (se leen capa por capa con mmap).

Rutas (ver el README del repositorio):
  - GLASGOW_PILOTO: carpeta de datos del grupo, con resultados_completo/ y splits/.
    Por defecto, datos/glasgow_piloto dentro del repo.
  - SALIDA_FUGA: dónde guardar las tablas. Por defecto, resultados/significado_palabra/fuga/.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------- Rutas ----------
RAIZ_REPO = Path(__file__).resolve().parents[2]
# Carpeta de datos del grupo (tabla.csv, activaciones .npy, partición). En Colab, por ejemplo:
#   os.environ["GLASGOW_PILOTO"] = "/content/drive/MyDrive/<carpeta_de_datos>"
GRUPO = Path(os.environ.get("GLASGOW_PILOTO", RAIZ_REPO / "datos" / "glasgow_piloto"))
BASE = GRUPO / "resultados_completo" / "significado_palabra"            # prompt base: tabla y activaciones
GLASGOW = GRUPO / "resultados_completo" / "palabra_completa_ultimo_token"  # de acá salen las medias humanas
SALIDA = Path(os.environ.get("SALIDA_FUGA", RAIZ_REPO / "resultados" / "significado_palabra" / "fuga"))
# R² por capa que obtuvo el grupo con la partición aleatoria (copia incluida en el repo)
R2_GRUPO = RAIZ_REPO / "resultados" / "significado_palabra" / "ridge" / "ridge_r2_por_capa.csv"

# ---------- Parámetros (los mismos de sofiallav2.ipynb) ----------
DIMS = ["VAL", "AROU", "DOM", "CNC", "IMAG", "FAM", "AOA", "SIZE", "GEND"]
ALPHAS = np.logspace(0, 6, 25)          # grilla de regularización: 25 valores entre 1 y 1.000.000
TEST_SIZE, N_FOLDS, SEED = 0.2, 5, 42   # 80/20, CV de 5 folds, semilla 42


def crear_split_agrupado(df, test_size, n_folds, seed):
    """Copia del modo "agrupado" de crear_split() en sofiallav2.ipynb.

    Todas las filas con la misma palabra_base (las acepciones de una palabra ambigua) van juntas
    a train o a test, y dentro del train, juntas al mismo fold."""
    n = len(df)
    fold = np.full(n, -1)
    grupos = df["palabra_base"].fillna(df["palabra"]).astype(str).values
    tam = pd.Series(grupos).value_counts()                  # filas por palabra_base
    nombres = np.array(sorted(tam.index))
    orden = nombres[np.random.RandomState(seed).permutation(len(nombres))]
    # Test: se agregan grupos completos, en orden aleatorio, hasta llegar a ~20% de las filas
    en_test, acumulado = set(), 0
    for g in orden:
        if acumulado >= test_size * n:
            break
        en_test.add(g)
        acumulado += tam[g]
    es_test = np.isin(grupos, list(en_test))
    idx_train, idx_test = np.where(~es_test)[0], np.where(es_test)[0]
    # Folds: cada grupo del train va entero al fold que tiene menos filas hasta ese momento
    carga, fold_de_grupo = np.zeros(n_folds), {}
    for g in orden:
        if g not in en_test:
            k = int(carga.argmin())
            fold_de_grupo[g] = k
            carga[k] += tam[g]
    fold[idx_train] = [fold_de_grupo[g] for g in grupos[idx_train]]
    return idx_train, idx_test, fold[idx_train]


def split_aleatorio(df):
    """Lee la partición aleatoria del grupo (por palabra_id) y devuelve índices de train, de test y
    el fold de cada fila de train."""
    s = pd.read_csv(GRUPO / "splits" / "glasgow_split_aleatorio_seed42.csv")
    m = df[["palabra_id"]].merge(s, on="palabra_id", how="left", validate="one_to_one")
    idx_train = np.where(m["split"] == "train")[0]
    idx_test = np.where(m["split"] == "test")[0]
    return idx_train, idx_test, m["fold"].values[idx_train].astype(int)


def r2(y, pred):
    """R² de cada propiedad y cada alpha a la vez. y: (m, d); pred: (k, m, d) -> (k, d)."""
    return 1 - ((y[None] - pred) ** 2).sum(1) / ((y - y.mean(0)) ** 2).sum(0)


def ajustar(X, Y):
    """Devuelve una función alpha_vec -> (coefs (k, p, d), interceptos (k, d)) para todos los alphas.

    Se centra X e Y (el intercepto no se penaliza) y se diagonaliza Xc'Xc una sola vez; después,
    cada alpha solo cambia el denominador (w + alpha)."""
    xm, ym = X.mean(0), Y.mean(0)
    Xc = X - xm
    w, V = np.linalg.eigh(Xc.T @ Xc)                  # autovalores w y autovectores V de Xc'Xc
    B = V.T @ (Xc.T @ (Y - ym))                       # (p, d)

    def coefs(alphas):
        C = np.stack([V @ (B / (w + a)[:, None]) for a in alphas])   # (k, p, d)
        return C, ym[None] - np.einsum("p,kpd->kd", xm, C)          # intercepto = ȳ − x̄'β
    return coefs


def una_capa(X, Y, idx_train, idx_test, fold_tr):
    """Ridge de una capa para las 9 propiedades: estandariza, elige alpha por CV y evalúa en test."""
    # Estandarizar con media y desvío del train (como StandardScaler); el test usa los mismos
    Xtr, Xte = X[idx_train], X[idx_test]
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    Ytr, Yte = Y[idx_train], Y[idx_test]
    # Validación cruzada solo dentro del train: R² medio de los 5 folds para cada alpha
    cv = np.zeros((len(ALPHAS), Y.shape[1]))
    for k in np.unique(fold_tr):
        tr, va = fold_tr != k, fold_tr == k
        C, b0 = ajustar(Xtr[tr], Ytr[tr])(ALPHAS)
        cv += r2(Ytr[va], np.einsum("mp,kpd->kmd", Xtr[va], C) + b0[:, None, :])
    cv /= len(np.unique(fold_tr))
    mejor = cv.argmax(0)                               # alpha elegido por propiedad
    # Reajustar con todo el train y el alpha elegido; el test se mira una sola vez, al final
    C, b0 = ajustar(Xtr, Ytr)(ALPHAS[np.unique(mejor)])
    pos = {a: i for i, a in enumerate(np.unique(mejor))}
    filas = []
    for j in range(Y.shape[1]):
        i = pos[mejor[j]]
        pred = Xte @ C[i][:, j] + b0[i, j]
        ss = ((Yte[:, j] - Yte[:, j].mean()) ** 2).sum()
        filas.append({"best_alpha": ALPHAS[mejor[j]], "r2_cv": cv[mejor[j], j],
                      "r2_test": 1 - ((Yte[:, j] - pred) ** 2).sum() / ss})
    return filas


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    ruta_act = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "activaciones_ultimo.npy"

    # Respuesta: medias humanas de las 9 propiedades, alineadas por palabra_id con el orden de las activaciones
    tabla = pd.read_csv(BASE / "tabla.csv", usecols=["palabra_id", "palabra", "palabra_base"])
    for d in DIMS:
        t = pd.read_csv(GLASGOW / d / "tabla.csv", usecols=["palabra_id", "humanos_M"])
        tabla = tabla.merge(t.rename(columns={"humanos_M": d}), on="palabra_id", how="left",
                            validate="one_to_one")
    if tabla[DIMS].isna().any().any():
        raise ValueError("Faltan medias humanas para alguna propiedad")
    Y = tabla[DIMS].to_numpy(float)

    # Predictores: activaciones (palabras × capas × 2560), leídas del disco a medida que se usan
    act = np.load(ruta_act, mmap_mode="r")
    if act.shape[0] != len(tabla):
        raise ValueError(f"Activaciones {act.shape} y tabla {len(tabla)} no coinciden")

    # Las dos particiones a comparar, y cuántas palabra_base quedan a ambos lados en cada una
    particiones = {"aleatorio": split_aleatorio(tabla),
                   "agrupado": crear_split_agrupado(tabla, TEST_SIZE, N_FOLDS, SEED)}
    bases = tabla["palabra_base"].values
    for modo, (tr, te, _) in particiones.items():
        cruz = len(set(bases[tr]) & set(bases[te]))
        print(f"{modo}: train {len(tr)}, test {len(te)}, palabra_base en ambos lados: {cruz}", flush=True)

    # Ridge capa por capa con cada partición; se guarda después de cada capa por si se corta
    filas = []
    for capa in range(act.shape[1]):
        t0 = time.time()
        X = np.asarray(act[:, capa, :], dtype=np.float64)
        for modo, (tr, te, fold_tr) in particiones.items():
            for d, f in zip(DIMS, una_capa(X, Y, tr, te, fold_tr)):
                filas.append({"modo": modo, "dimension": d, "layer": capa, **f})
        pd.DataFrame(filas).to_csv(SALIDA / "fuga_r2_por_capa.csv", index=False)
        print(f"capa {capa:2d} lista ({time.time() - t0:.0f} s)", flush=True)

    # Control: con la partición aleatoria tiene que salir el mismo R² que obtuvo el grupo
    res = pd.DataFrame(filas)
    previo = pd.read_csv(R2_GRUPO)
    chequeo = res[res.modo == "aleatorio"].merge(previo, on=["dimension", "layer"], suffixes=("", "_grupo"))
    print("Diferencia máxima con el R² de test del grupo (control):",
          f"{(chequeo.r2_test - chequeo.r2_test_grupo).abs().max():.2e}")

    # Resumen: R² de test en la capa elegida por CV, con cada partición, y la diferencia entre ambas
    resumen = []
    for (modo, d), g in res.groupby(["modo", "dimension"]):
        cv = g.loc[g.r2_cv.idxmax()]
        resumen.append({"modo": modo, "dimension": d, "capa_por_cv": int(cv.layer),
                        "r2_test_en_capa_cv": cv.r2_test, "r2_test_max": g.r2_test.max()})
    resumen = pd.DataFrame(resumen).pivot(index="dimension", columns="modo")
    resumen.columns = [f"{a}_{b}" for a, b in resumen.columns]
    resumen["caida_r2"] = resumen.r2_test_en_capa_cv_aleatorio - resumen.r2_test_en_capa_cv_agrupado
    resumen.to_csv(SALIDA / "fuga_resumen.csv")
    print(resumen.round(3).to_string())


if __name__ == "__main__":
    main()
