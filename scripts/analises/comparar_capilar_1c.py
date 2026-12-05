"""Capilar YOLO11s: modelo atual (treinado com duas classes) x treinado só com a classe Capilar, fold a fold.

    python -X utf8 scripts/analises/comparar_capilar_1c.py
"""
from __future__ import annotations

import glob
import json
import os

R = r"D:\projeto_placentas_clayton\experimentos\benchmark"
FOLDS = ["", "test-TOSTADA_val-ROSILHA-M", "test-ROSILHA-M_val-TORDILHA", "test-TORDILHA_val-TP", "test-TP_val-ZAINA-679",
         "test-ZAINA-679_val-ZAZA"]


def achar(variante: str, fold: str):
    pad = f"capilar__ultralytics__yolo11s-seg__{variante}__{fold + '__' if fold else ''}s0__*"
    ds = [d for d in glob.glob(os.path.join(R, pad)) if os.path.exists(os.path.join(d, "DONE"))]
    return ds[0] if ds else None


def metricas(d: str) -> dict:
    """Métricas no campo inteiro (SAHI), as usadas na monografia; AP por ladrilho."""
    m = json.load(open(os.path.join(d, "metrics_test.json"), encoding="utf-8"))
    f = m["field"]
    mo = f["morphometry"]
    return {
        "conf": m["conf_star"],
        "precisão": f["instance"]["precision"], "revocação": f["instance"]["recall"], "F1": f["instance"]["f1"],
        "Dice": f["pixel"]["dice_pooled"],
        "erro área soma": mo["area_sum"]["mean_abs_rel_error"], "erro área união": mo["area_union"]["mean_abs_rel_error"],
        "erro contagem": mo["count"]["mean_abs_error"],
        "AP (ladrilho)": m["report"]["coco_ap"]["ap"],
    }


def main() -> None:
    for fold in FOLDS:
        a, b = achar("none", fold), achar("none-1c", fold)
        nome = fold or "fold principal (teste ZAZA)"
        if not (a and b):
            print(f"{nome}: ainda sem as duas runs")
            continue
        ma, mb = metricas(a), metricas(b)
        print(f"\n{nome}")
        for k in ma:
            va, vb = ma.get(k), mb.get(k)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                print(f"  {k:22s} duas classes {va:9.4f} | só capilar {vb:9.4f} | dif {vb - va:+.4f}")


if __name__ == "__main__":
    main()
