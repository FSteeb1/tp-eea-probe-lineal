"""Ridge por capa con el prompt base y control de fuga por palabras ambiguas.

Las activaciones del prompt base no dependen de la propiedad, así que un solo ajuste por capa sirve
para las nueve. Usa el mismo procedimiento que 01_ridge_por_capa.ipynb con dos particiones:
  - aleatoria (la de splits/): da los resultados del prompt base que usan el notebook 04 y las figuras;
  - agrupada por palabra_base (las acepciones de una palabra van todas a train o todas a test):
    se compara con la aleatoria para ver si hay fuga entre acepciones.
El ridge se resuelve por autovalores (Xc'Xc = V diag(w) V'), así una sola descomposición por capa sirve
para los 25 λ y las nueve propiedades.

Uso: python 02_ridge_prompt_base_y_control_fuga.py [ruta_local_de_activaciones.npy]
Entrada: carpeta GLASGOW_PILOTO (ver el README).
Salida:
  - resultados/significado_palabra/fuga/ (o SALIDA_FUGA): R² por capa con las dos particiones y resumen;
  - GLASGOW_PILOTO/resultados_completo/significado_palabra/ridge/ (o SALIDA_RIDGE): predicciones de test
    por capa (ridge_predicciones_test.npz) y capa elegida por CV (ridge_resumen_dimensiones.csv),
    con la partición aleatoria.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------- Rutas ----------
RAIZ_REPO = Path(__file__).resolve().parents[2]
# Carpeta de datos (tabla.csv, activaciones .npy, partición). En Colab, por ejemplo:
#   os.environ["GLASGOW_PILOTO"] = "/content/drive/MyDrive/<carpeta_de_datos>"
DATOS = Path(os.environ.get("GLASGOW_PILOTO", RAIZ_REPO / "datos" / "glasgow_piloto"))
BASE = DATOS / "resultados_completo" / "significado_palabra"            # prompt base: tabla y activaciones
GLASGOW = DATOS / "resultados_completo" / "palabra_completa_ultimo_token"  # de acá salen las medias humanas
SALIDA = Path(os.environ.get("SALIDA_FUGA", RAIZ_REPO / "resultados" / "significado_palabra" / "fuga"))
SALIDA_RIDGE = Path(os.environ.get("SALIDA_RIDGE", BASE / "ridge"))     # lo que lee el notebook 04
# R² por capa del ajuste original, con la partición aleatoria
R2_ORIGINAL = RAIZ_REPO / "resultados" / "significado_palabra" / "ridge" / "ridge_r2_por_capa.csv"

# ---------- Parámetros (los mismos de 01_ridge_por_capa.ipynb) ----------
DIMS = ["VAL", "AROU", "DOM", "CNC", "IMAG", "FAM", "AOA", "SIZE", "GEND"]
ALPHAS = np.logspace(0, 6, 25)          # grilla de regularización: 25 valores entre 1 y 1.000.000
TEST_SIZE, N_FOLDS, SEED = 0.2, 5, 42   # 80/20, CV de 5 folds, semilla 42


def crear_split_agrupado(df, test_size, n_folds, seed):
    """Copia del modo "agrupado" de crear_split() en 01_ridge_por_capa.ipynb.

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
    """Lee la partición aleatoria (por palabra_id) y devuelve índices de train, de test y
    el fold de cada fila de train."""
    s = pd.read_csv(DATOS / "splits" / "glasgow_split_aleatorio_seed42.csv")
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
    """Ridge de una capa para las 9 propiedades: estandariza, elige alpha por CV y evalúa en test.
    Devuelve una fila de resultados por propiedad y las predicciones de test (n_test, 9)."""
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
    filas, preds = [], np.zeros_like(Yte)
    for j in range(Y.shape[1]):
        i = pos[mejor[j]]
        preds[:, j] = Xte @ C[i][:, j] + b0[i, j]
        ss = ((Yte[:, j] - Yte[:, j].mean()) ** 2).sum()
        filas.append({"best_alpha": ALPHAS[mejor[j]], "r2_cv": cv[mejor[j], j],
                      "r2_test": 1 - ((Yte[:, j] - preds[:, j]) ** 2).sum() / ss})
    return filas, preds


def guardar_prompt_base(res, preds, tabla, Y, idx_test):
    """Guarda, con la partición aleatoria, las predicciones de test de cada capa y la capa elegida por CV."""
    SALIDA_RIDGE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SALIDA_RIDGE / "ridge_predicciones_test.npz",
                        pred_test=np.stack(preds),                     # (capas, n_test, propiedades)
                        y_test=Y[idx_test], idx_test=idx_test,
                        palabra_id_test=tabla["palabra_id"].values[idx_test], dimensiones=np.array(DIMS))
    aleatorio = res[res.modo == "aleatorio"]
    elegida = aleatorio.loc[aleatorio.groupby("dimension").r2_cv.idxmax()]
    elegida = elegida.rename(columns={"layer": "mejor_capa", "best_alpha": "alpha"})
    elegida[["dimension", "mejor_capa", "alpha", "r2_cv", "r2_test"]].to_csv(
        SALIDA_RIDGE / "ridge_resumen_dimensiones.csv", index=False)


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
    filas, preds_aleatorio = [], []
    for capa in range(act.shape[1]):
        t0 = time.time()
        X = np.asarray(act[:, capa, :], dtype=np.float64)
        for modo, (tr, te, fold_tr) in particiones.items():
            res_capa, preds = una_capa(X, Y, tr, te, fold_tr)
            if modo == "aleatorio":
                preds_aleatorio.append(preds)
            for d, f in zip(DIMS, res_capa):
                filas.append({"modo": modo, "dimension": d, "layer": capa, **f})
        pd.DataFrame(filas).to_csv(SALIDA / "fuga_r2_por_capa.csv", index=False)
        print(f"capa {capa:2d} lista ({time.time() - t0:.0f} s)", flush=True)

    # Control: con la partición aleatoria tiene que salir el mismo R² que el ajuste original
    res = pd.DataFrame(filas)
    guardar_prompt_base(res, preds_aleatorio, tabla, Y, particiones["aleatorio"][1])
    previo = pd.read_csv(R2_ORIGINAL)
    chequeo = res[res.modo == "aleatorio"].merge(previo, on=["dimension", "layer"], suffixes=("", "_original"))
    print("Diferencia máxima con el R² de test original (control):",
          f"{(chequeo.r2_test - chequeo.r2_test_original).abs().max():.2e}")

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
