"""Vista capilar_tiles3x3_1c: os mesmos ladrilhos de capilar_tiles3x3, com só a classe Capilar (id 0).

Teste (fase 10): o modelo de capilares foi treinado com duas classes (capilar e microcotilédone) e avaliado só na de
capilar; esta vista permite treinar o mesmo modelo, com a mesma receita, só com a classe de capilar.
As imagens são hard links (não ocupam espaço); os rótulos perdem as linhas da classe 1.

    python -X utf8 scripts/dados/build_view_capilar_1c.py            # todos os folds
    python -X utf8 scripts/dados/build_view_capilar_1c.py --fold test-ZAZA_val-TOSTADA
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

DATASETS = Path(r"D:\projeto_placentas_clayton\datasets\splits_por_egua")
SPLITS = ("train", "valid", "test")


def build(fold_dir: Path) -> dict:
    src, dst = fold_dir / "capilar_tiles3x3", fold_dir / "capilar_tiles3x3_1c"
    if (dst / "build_1c.json").exists():
        return json.loads((dst / "build_1c.json").read_text(encoding="utf-8"))
    if dst.exists():
        shutil.rmtree(dst)
    rel = {"fold": fold_dir.name}
    for split in SPLITS:
        (dst / split / "images").mkdir(parents=True)
        (dst / split / "labels").mkdir(parents=True)
        n_img = kept = dropped = 0
        for img in (src / split / "images").iterdir():
            try:
                os.link(img, dst / split / "images" / img.name)
            except OSError:
                shutil.copy2(img, dst / split / "images" / img.name)
            n_img += 1
        for lbl in (src / split / "labels").glob("*.txt"):
            linhas = [ln for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            cap = [ln for ln in linhas if int(float(ln.split()[0])) == 0]
            kept += len(cap)
            dropped += len(linhas) - len(cap)
            (dst / split / "labels" / lbl.name).write_text("\n".join(cap) + ("\n" if cap else ""), encoding="utf-8")
        rel[split] = {"imagens": n_img, "capilares": kept, "microcotiledones_removidos": dropped}
    (dst / "data.yaml").write_text(
        f"path: {dst.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 1\nnames:\n  0: Capilar\n",
        encoding="utf-8")
    (dst / "build_1c.json").write_text(json.dumps(rel, indent=1), encoding="utf-8")
    return rel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default=None)
    a = ap.parse_args()
    folds = [DATASETS / a.fold] if a.fold else sorted(p for p in DATASETS.iterdir() if (p / "capilar_tiles3x3").exists())
    for f in folds:
        print(json.dumps(build(f), ensure_ascii=False))


if __name__ == "__main__":
    main()
