"""Capilar YOLO11s com duas classes (adotado) x só a classe Capilar: seis folds, campo inteiro (SAHI).

Médias e desvio-padrão entre as seis éguas de teste e comparação pareada nos 180 campos (bootstrap de 2.000
reamostragens dos campos, as mesmas para os dois modelos; mesmo protocolo da comparação entre finalistas).

    python -X utf8 scripts/analises/comparar_capilar_1c_pareado.py
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

R = r"D:\projeto_placentas_clayton\experimentos\benchmark"
FOLDS = {"": "ZAZA", "test-TOSTADA_val-ROSILHA-M": "TOSTADA", "test-ROSILHA-M_val-TORDILHA": "ROSILHA-M",
         "test-TORDILHA_val-TP": "TORDILHA", "test-TP_val-ZAINA-679": "TP", "test-ZAINA-679_val-ZAZA": "ZAINA-679"}


def run(variante: str, fold: str) -> str:
    pad = f"capilar__ultralytics__yolo11s-seg__{variante}__{fold + '__' if fold else ''}s0__*"
    ds = [d for d in glob.glob(os.path.join(R, pad)) if os.path.exists(os.path.join(d, "DONE"))]
    assert len(ds) == 1, (variante, fold, ds)
    return ds[0]


def campos(variante: str) -> pd.DataFrame:
    linhas = []
    for fold, egua in FOLDS.items():
        rows = json.load(open(os.path.join(run(variante, fold), "perimage_test.json"), encoding="utf-8"))["field"]["rows"]
        for i, r in enumerate(rows):
            linhas.append({"egua": egua, "i": i, **r})
    return pd.DataFrame(linhas)


def estat(d: pd.DataFrame) -> dict:
    tp, fp, fn = d.tp.sum(), d.fp.sum(), d.fn.sum()
    return {"F1": 2 * tp / (2 * tp + fp + fn),
            "Dice": 2 * d.inter.sum() / (d.area_pred_union.sum() + d.area_gt_union.sum()),
            "erro área (%)": 100 * (abs(d.area_pred_sum - d.area_gt_sum) / d.area_gt_sum).mean(),
            "erro contagem": abs(d.n_pred - d.n_gt).mean()}


def main() -> None:
    a, b = campos("none"), campos("none-1c")
    assert (a[["egua", "i", "n_gt"]].values == b[["egua", "i", "n_gt"]].values).all(), "campos desalinhados"

    print("Por égua de teste (campo inteiro)")
    tab = []
    for egua in FOLDS.values():
        ea, eb = estat(a[a.egua == egua]), estat(b[b.egua == egua])
        tab.append({"égua": egua, **{f"{k} | 2 cl.": v for k, v in ea.items()}, **{f"{k} | 1 cl.": v for k, v in eb.items()}})
    t = pd.DataFrame(tab).set_index("égua")
    for k in ("F1", "Dice", "erro área (%)", "erro contagem"):
        print(f"\n  {k}")
        for egua, r in t.iterrows():
            print(f"    {egua:10s} duas classes {r[f'{k} | 2 cl.']:8.3f} | só capilar {r[f'{k} | 1 cl.']:8.3f}")
        print(f"    {'média±dp':10s} duas classes {t[f'{k} | 2 cl.'].mean():8.3f} ± {t[f'{k} | 2 cl.'].std():.3f}"
              f" | só capilar {t[f'{k} | 1 cl.'].mean():8.3f} ± {t[f'{k} | 1 cl.'].std():.3f}")

    print("\nComparação pareada nos 180 campos (só capilar menos duas classes; bootstrap de 2.000 reamostragens)")
    idx = np.random.default_rng(0).integers(0, len(a), (2000, len(a)))
    obs_a, obs_b = estat(a), estat(b)
    for k in obs_a:
        dif = np.array([estat(b.iloc[j])[k] - estat(a.iloc[j])[k] for j in idx])
        p = min(1.0, 2 * min((dif <= 0).mean(), (dif >= 0).mean()))
        lo, hi = np.percentile(dif, [2.5, 97.5])
        print(f"  {k:14s} duas classes {obs_a[k]:8.3f} | só capilar {obs_b[k]:8.3f} | dif {obs_b[k] - obs_a[k]:+.3f} "
              f"IC95% [{lo:+.3f}; {hi:+.3f}] p={max(p, 1 / 2000):.3f}")
    sem = a.egua != "TOSTADA"
    print("\nSem a TOSTADA (150 campos): F1 duas classes %.3f | só capilar %.3f" % (estat(a[sem])["F1"], estat(b[sem])["F1"]))


if __name__ == "__main__":
    main()
