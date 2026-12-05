"""Lote efetivo de cada treino YOLO, lido do checkpoint (o Ultralytics reduz o lote em caso de falta de memória e grava
o valor reduzido em train_args; o args.yaml e o batch_used do runner continuam mostrando o valor pedido).

    python -X utf8 scripts/treino/auditar_lotes.py
"""
from __future__ import annotations

import glob
import os

import torch

R = r"D:\projeto_placentas_clayton\experimentos\benchmark"
GRUPOS = [
    ("micro YOLO26s, sem normalização (referência)", "micro__ultralytics__yolo26s-seg__none__*"),
    ("micro YOLO26s, Reinhard", "micro__ultralytics__yolo26s-seg__reinhard__*"),
    ("capilar YOLO11s, sem normalização (referência)", "capilar__ultralytics__yolo11s-seg__none__*"),
    ("capilar YOLO11s, Reinhard", "capilar__ultralytics__yolo11s-seg__reinhard__*"),
    ("capilar YOLO11s, só a classe Capilar", "capilar__ultralytics__yolo11s-seg__none-1c__*"),
]


def lote(run_dir: str):
    for w in ("last.pt", "best.pt"):
        p = os.path.join(run_dir, "train", "run", "weights", w)
        if os.path.exists(p):
            return torch.load(p, map_location="cpu", weights_only=False).get("train_args", {}).get("batch")
    return None


def main() -> None:
    for nome, pad in GRUPOS:
        print(f"\n{nome}")
        for d in sorted(glob.glob(os.path.join(R, pad))):
            fim = "concluída" if os.path.exists(os.path.join(d, "DONE")) else "incompleta"
            print(f"  lote {lote(d)!s:>4}  {fim:10s}  {os.path.basename(d)}")


if __name__ == "__main__":
    main()
