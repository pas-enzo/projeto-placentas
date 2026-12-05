"""Medidas da ANOTAÇÃO manual das imagens externas que foram anotadas no Roboflow (export de 2026-11-26).

O export (datasets/originais/externas_anotadas_roboflow) traz as 180 imagens do conjunto antigo e as imagens novas anotadas;
aqui entram só as novas, que pertencem ao conjunto externo de 150 imagens (run2). As medidas seguem a mesma
convenção de ENTREGA_REINHARD_150/medidas_por_imagem.csv (exportar_entrega_run2.py), para comparar linha a linha:
área = união das máscaras no campo nativo, barra de 50 µm = 466 px, % de capilar sobre a área de microcotilédone.
Polígonos com menos de três pontos (sem área) são descartados, como no conjunto antigo.

Saída: escritos/artigo_vet/entregas_isadora/ENTREGA_ANOTADAS_NOVAS/
  medidas_anotadas_por_imagem.csv   uma linha por imagem, formato brasileiro (; e vírgula decimal)
  resumo_por_egua_regiao.csv        média e desvio-padrão por égua e região

    python -X utf8 scripts/entregas/exportar_medidas_anotadas_novas.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.eval.instances import read_gt_polygons, union_mask  # noqa: E402

SRC = Path(r"D:\projeto_placentas_clayton\datasets\originais\externas_anotadas_roboflow")
OUT = Path(r"D:\projeto_placentas_clayton\escritos\artigo_vet\entregas_isadora\ENTREGA_ANOTADAS_NOVAS")
REF150 = Path(r"D:\projeto_placentas_clayton\escritos\artigo_vet\entregas_isadora\ENTREGA_REINHARD_150\medidas_por_imagem.csv")
H, W = 3096, 4140
UM2_PX = (50 / 466) ** 2           # barra de 50 µm = 466 px nas imagens externas
CAMPO_UM2 = H * W * UM2_PX
ANTIGAS = re.compile(r"^(ROSILHA|TORDILHA|TP|ZAINA|ZAZA|TOSTADA)", re.I)
CLS_CAP, CLS_MICRO = 0, 1          # data.yaml do export: ['Capilar', 'microcotiledone']
BR = dict(index=False, encoding="utf-8-sig", sep=";", decimal=",")


def nome_150(base: str) -> str:
    """'2-Campana-CG-10' -> 'CAMPANA 2 CG 10' (nome usado na entrega das 150 imagens)."""
    num, egua, regiao, campo = base.split("-")
    return f"{egua.upper()} {num} {regiao.upper()} {int(campo)}"


def medir(label: Path, cls: int) -> tuple[int, float]:
    insts = read_gt_polygons(label, H, W, cls)
    return len(insts), (float(union_mask(insts, H, W).sum()) * UM2_PX if insts else 0.0)


def main() -> None:
    linhas = []
    for split in ("train", "valid", "test"):
        for img in sorted((SRC / split / "images").iterdir()):
            base = re.sub(r"_(jpg|jpeg|png|tif)\.rf\.[0-9a-f]+$", "", img.stem, flags=re.I)
            if ANTIGAS.match(base):
                continue
            label = SRC / split / "labels" / f"{img.stem}.txt"
            nm, am = medir(label, CLS_MICRO)
            nc, ac = medir(label, CLS_CAP)
            nome = nome_150(base)
            t = nome.split()
            linhas.append({"imagem": nome, "egua": f"{t[0]} {t[1]}", "regiao": t[2], "campo": int(t[3]),
                           "micro_contagem": nm, "micro_area_um2": am, "capilar_contagem": nc, "capilar_area_um2": ac,
                           "micro_pct_do_campo": 100 * am / CAMPO_UM2,
                           "capilar_pct_da_area_micro": 100 * ac / am if am else float("nan")})
    n = pd.DataFrame(linhas).sort_values(["egua", "regiao", "campo"]).round(2)
    OUT.mkdir(parents=True, exist_ok=True)
    n.to_csv(OUT / "medidas_anotadas_por_imagem.csv", **BR)

    cols = ["micro_contagem", "micro_area_um2", "micro_pct_do_campo",
            "capilar_contagem", "capilar_area_um2", "capilar_pct_da_area_micro"]
    g = n.groupby(["egua", "regiao"])[cols].agg(["mean", "std"]).round(2)
    g.columns = [f"{c}_{'media' if s == 'mean' else 'dp'}" for c, s in g.columns]
    g.insert(0, "n_campos", n.groupby(["egua", "regiao"]).size())
    g.reset_index().to_csv(OUT / "resumo_por_egua_regiao.csv", **BR)

    ref = set(pd.read_csv(REF150, sep=";", encoding="utf-8-sig").imagem) if REF150.exists() else set()
    fora = sorted(set(n.imagem) - ref)
    print(f"pronto: {OUT} | {len(n)} imagens | {n.micro_contagem.sum()} microcotilédones, {n.capilar_contagem.sum()} capilares")
    print("imagens sem correspondente na entrega das 150:", fora or "nenhuma")


if __name__ == "__main__":
    main()
