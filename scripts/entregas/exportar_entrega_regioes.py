"""Entrega por REGIAO uterina das 180 laminas anotadas, com predicao fora do fold (cada egua medida pelo modelo do fold
em que ela foi o teste, ou seja, por um modelo que nao a viu no treino nem na validacao).

Le o que dataset_vs_modelo.py gerou em experimentos/inferencias/anotadas_180_oof_regioes (variantes OOF_reinhard e OOF_none; nao roda
modelo). Regioes pelo nome da lamina: B = corno gravidico (CG), D = corno nao gravidico (CNG), G = corpo do utero (CU).
Areas = area ocupada (uniao das mascaras, um2; barra de 50 um = 469 px); % de capilar = uniao dos capilares sobre a uniao
dos microcotiledones, como na entrega das 150 imagens externas.

Saidas (CSV em formato brasileiro: ; entre colunas e virgula decimal):
  escritos/artigo_vet/entregas_isadora/ENTREGA_REGIOES/         Reinhard (para a veterinaria)
      LEIA-ME.txt, 1_por_imagem.csv, 2_resumo_por_regiao.csv, 3_resumo_por_egua_e_regiao.csv, 4_imagens_comparativas_180/
  experimentos/inferencias/anotadas_180_oof_regioes/conferencia_sem_normalizacao/  mesmas tabelas sem normalizacao (so para conferencia)

    python -X utf8 scripts/entregas/exportar_entrega_regioes.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import caminhos as C  # noqa: E402
SRC = C.INF_180_OOF
SAIDAS = {"OOF_reinhard": C.ENTREGAS / "ENTREGA_REGIOES", "OOF_none": C.INF_180_OOF / "conferencia_sem_normalizacao"}
REGIAO = {"B": "Corno gravidico (CG)", "D": "Corno nao gravidico (CNG)", "G": "Corpo do utero (CU)"}
ORDEM_REG = list(REGIAO.values())
BR = dict(index=False, encoding="utf-8-sig", sep=";", decimal=",")
# (rotulo na planilha, coluna base em lamina_comparacao, tipo): tipo 'pct' = porcentagem (erro em pontos percentuais)
MEDIDAS = [("Microcotiledones - contagem", "micro_n", "n"),
           ("Microcotiledones - area ocupada (um2)", "micro_area_uniao_um2", "area"),
           ("Microcotiledones - % do campo", "micro_pct_do_campo", "pct"),
           ("Capilares - contagem", "capilar_n", "n"),
           ("Capilares - area ocupada (um2)", "capilar_area_uniao_um2", "area"),
           ("Capilares - % da area de microcotiledone", "capilar_pct_uniao", "pct")]

LEIA_ME = """ENTREGA POR REGIAO UTERINA - 180 laminas anotadas (6 eguas x 3 regioes x 10 campos)
{versao}

COMO O MODELO FOI APLICADO
Cada egua foi medida pelo modelo do fold em que ela foi a egua de teste, ou seja, por um modelo que nao viu nenhuma
imagem dela no treino nem na validacao. Assim, as 180 laminas sao avaliacoes independentes (na entrega anterior, um
unico modelo media as 180, e 150 delas tinham sido vistas por ele). Modelos: YOLO26s (microcotiledones) e YOLO11s
(capilares), os mesmos do artigo, {norm_txt}

REGIOES (letra no nome da lamina)
  B = corno gravidico (CG)   D = corno nao gravidico (CNG)   G = corpo do utero (CU)

MEDIDAS
  contagem          numero de estruturas no campo
  area ocupada      area da uniao das mascaras, em um2 (sobreposicoes contadas uma vez; barra de 50 um = 469 px)
  % do campo        area ocupada pelos microcotiledones sobre a area total do campo
  % de capilar      area ocupada pelos capilares sobre a area ocupada pelos microcotiledones

ARQUIVOS
  1_por_imagem.csv                  uma linha por lamina: anotado (especialista) x modelo e a diferenca
                                    (diferenca = modelo - anotado; em % para areas, em pontos para porcentagens)
  2_resumo_por_regiao.csv           por regiao e medida (60 laminas cada)
  3_resumo_por_egua_e_regiao.csv    por egua, regiao e medida (10 laminas cada)
  4_imagens_comparativas_180/       imagem de entrada | anotacao do especialista | deteccao do modelo
                                    (contorno verde = microcotiledones, azul = capilares)

COLUNAS DOS RESUMOS
  media_anotado, dp_anotado, media_modelo, dp_modelo   media e desvio-padrao das laminas
  vies                  media de (modelo - anotado): positivo = o modelo mede a mais; negativo = a menos
  vies_pct              vies em % da media anotada (so contagem e area)
  erro_abs_medio        media do erro absoluto |modelo - anotado|
  erro_abs_medio_pct    media do erro absoluto relativo, em % de cada lamina (so contagem e area)
  limite_inf_95, limite_sup_95   limites de concordancia de Bland-Altman (vies +- 1,96 desvios-padrao das diferencas)
  correlacao_pearson    correlacao entre anotado e modelo
  concordancia_ccc      coeficiente de concordancia de Lin (1 = concordancia perfeita)
Arquivos em formato brasileiro (ponto e virgula entre colunas, virgula decimal): abrem direto no Excel.
"""


def ccc(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return np.nan
    return 2 * np.cov(x, y, ddof=0)[0, 1] / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)


def resumo(a: pd.Series, m: pd.Series, tipo: str) -> dict:
    a, m = a.to_numpy(float), m.to_numpy(float)
    d = m - a
    r = {"n_laminas": len(a), "media_anotado": a.mean(), "dp_anotado": a.std(ddof=1), "media_modelo": m.mean(),
         "dp_modelo": m.std(ddof=1), "vies": d.mean(), "vies_pct": np.nan, "erro_abs_medio": np.abs(d).mean(),
         "erro_abs_medio_pct": np.nan, "limite_inf_95": d.mean() - 1.96 * d.std(ddof=1),
         "limite_sup_95": d.mean() + 1.96 * d.std(ddof=1),
         "correlacao_pearson": np.corrcoef(a, m)[0, 1] if len(a) > 2 else np.nan, "concordancia_ccc": ccc(a, m)}
    if tipo != "pct":
        ok = a != 0
        r["vies_pct"] = 100 * d.mean() / a.mean()
        r["erro_abs_medio_pct"] = 100 * np.abs(d[ok] / a[ok]).mean()
    return r


def tabela_resumo(t: pd.DataFrame, por: list[str]) -> pd.DataFrame:
    linhas = []
    for chave, g in t.groupby(por, sort=False, observed=True):
        chave = chave if isinstance(chave, tuple) else (chave,)
        for rot, col, tipo in MEDIDAS:
            linhas.append({**dict(zip(por, chave)), "medida": rot, **resumo(g[f"{col}_anotado"], g[f"{col}_modelo"], tipo)})
    return pd.DataFrame(linhas)


def montar(comp: pd.DataFrame, var: str) -> pd.DataFrame:
    c = comp[comp.variante == var].copy()
    assert len(c) == 180 and c.lamina.is_unique, (var, len(c))
    c["regiao"] = c.lamina.str.extract(r"-([BDG])_\d+$")[0].map(REGIAO)
    assert c.regiao.notna().all()
    for lado in ("anotado", "modelo"):
        c[f"capilar_pct_uniao_{lado}"] = 100 * c[f"capilar_area_uniao_um2_{lado}"] / c[f"micro_area_uniao_um2_{lado}"]
    c["regiao"] = pd.Categorical(c.regiao, ORDEM_REG, ordered=True)
    return c.sort_values(["egua", "regiao", "lamina"]).reset_index(drop=True)


def por_imagem(c: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame({"lamina": c.lamina, "egua": c.egua, "regiao": c.regiao.astype(str),
                      "campo": c.lamina.str.extract(r"_(\d+)$")[0].astype(int)})
    for rot, col, tipo in MEDIDAS:
        nome = (col.replace("_area_uniao_um2", "_area_ocupada_um2").replace("_n", "_contagem")
                .replace("capilar_pct_uniao", "capilar_pct_da_area_micro"))
        a, m = c[f"{col}_anotado"], c[f"{col}_modelo"]
        t[f"{nome}_anotado"], t[f"{nome}_modelo"] = a, m
        if tipo == "pct":
            t[f"{nome}_diferenca_pontos"] = m - a
        elif tipo == "n":
            t[f"{nome}_diferenca"] = m - a
        else:
            t[f"{nome}_diferenca_pct"] = 100 * (m - a) / a
    return t.round(2)


def main() -> None:
    comp = pd.read_csv(SRC / "lamina_comparacao.csv", encoding="utf-8-sig")
    for var, out in SAIDAS.items():
        c = montar(comp, var)
        out.mkdir(parents=True, exist_ok=True)
        por_imagem(c).to_csv(out / "1_por_imagem.csv", **BR)
        reg = tabela_resumo(c, ["regiao"])
        reg["regiao"] = reg.regiao.astype(str)
        reg.round(3).to_csv(out / "2_resumo_por_regiao.csv", **BR)
        er = tabela_resumo(c, ["egua", "regiao"])
        er["regiao"] = er.regiao.astype(str)
        er.round(3).to_csv(out / "3_resumo_por_egua_e_regiao.csv", **BR)
        norm_txt = ("treinados com normalizacao de cor de Reinhard e aplicados a imagens normalizadas com Reinhard (a "
                    "mesma normalizacao das entregas anteriores e das imagens externas)." if var == "OOF_reinhard"
                    else "sem normalizacao de cor (versao de conferencia).")
        versao = "Versao: Reinhard" if var == "OOF_reinhard" else "Versao: sem normalizacao (conferencia)"
        (out / "LEIA-ME.txt").write_text(LEIA_ME.format(versao=versao, norm_txt=norm_txt), encoding="utf-8")
        imgs = SRC / "imagens_comparativas" / var
        if var == "OOF_reinhard" and imgs.exists():
            dst = out / "4_imagens_comparativas_180"
            dst.mkdir(exist_ok=True)
            for f in imgs.glob("*.jpg"):
                shutil.copy2(f, dst / f.name)
        print(f"{var} -> {out}: {len(c)} laminas, imagens: "
              f"{len(list((out / '4_imagens_comparativas_180').glob('*.jpg'))) if var == 'OOF_reinhard' else '-'}")
        print(reg[reg.medida.str.contains("area ocupada")][["regiao", "medida", "media_anotado", "media_modelo",
                                                            "erro_abs_medio_pct", "concordancia_ccc"]].round(3).to_string())


if __name__ == "__main__":
    main()
