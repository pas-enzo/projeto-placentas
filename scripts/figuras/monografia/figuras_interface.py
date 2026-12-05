"""Monta as figuras da interface (Cap. 4) a partir das capturas em alta resolução de captura_interface.py.

    python -X utf8 scripts/figuras/monografia/figuras_interface.py

Estilo: painéis com cantos arredondados sobre fundo branco, espaçamento uniforme e letra de painel em um selo
com a cor de destaque da interface. Os títulos ficam na legenda da figura, não dentro da imagem.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HD = Path(r"D:\projeto_placentas_clayton\escritos\monografia\capturas_interface\hd")
OUT = Path(r"D:\projeto_placentas_clayton\escritos\monografia\latex\figs")
LARGURA = 3000
VAO = 44                      # espaço entre painéis
RAIO = 22                     # cantos arredondados
FUNDO_APP = (30, 31, 34)      # cor de fundo da interface (#1e1f22)
DESTAQUE = (94, 109, 186)     # cor de destaque da interface (#5E6DBA)
FONTE = r"C:\Windows\Fonts\segoeuib.ttf"


def abre(nome: str) -> Image.Image:
    return Image.open(HD / f"{nome}.png").convert("RGB")


def comprime_faixas(img: Image.Image, limiar: int = 45, manter: int = 18) -> Image.Image:
    """Remove faixas horizontais vazias (escuras) longas, deixando `manter` px de cada uma."""
    a = np.asarray(img)
    vazia = (a.max(axis=2) < limiar).mean(axis=1) > 0.985
    linhas, i = [], 0
    while i < len(vazia):
        if not vazia[i]:
            linhas.append(i)
            i += 1
            continue
        j = i
        while j < len(vazia) and vazia[j]:
            j += 1
        linhas.extend(range(i, min(j, i + manter)))
        i = j
    return Image.fromarray(a[linhas])


def empilha(imgs: list[Image.Image], vao: int = 0) -> Image.Image:
    w = max(i.width for i in imgs)
    out = Image.new("RGB", (w, sum(i.height for i in imgs) + vao * (len(imgs) - 1)), FUNDO_APP)
    y = 0
    for i in imgs:
        out.paste(i, (0, y))
        y += i.height + vao
    return out


def arredonda(img: Image.Image) -> Image.Image:
    m = Image.new("L", img.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, img.width - 1, img.height - 1), RAIO, fill=255)
    out = Image.new("RGBA", img.size)
    out.paste(img, (0, 0), m)
    return out


MARGEM_TOPO = 112   # faixa escura acima do conteúdo, onde fica a letra do painel
MARGEM = 26


def recorte_claro(img: Image.Image, limiar: int = 150, folga: int = 6) -> Image.Image:
    """Recorta a região da imagem histológica (pixels claros) dentro de uma captura escura."""
    a = np.asarray(img).max(axis=2) > limiar
    ys = np.where(a.mean(axis=1) > 0.2)[0]
    xs = np.where(a.mean(axis=0) > 0.2)[0]
    return img.crop((max(0, xs[0] - folga), max(0, ys[0] - folga), min(img.width, xs[-1] + folga), min(img.height, ys[-1] + folga)))


def moldura(img: Image.Image) -> Image.Image:
    """Põe a captura num cartão escuro com uma faixa no topo para a letra, sem cobrir o conteúdo."""
    out = Image.new("RGB", (img.width + 2 * MARGEM, img.height + MARGEM_TOPO + MARGEM), FUNDO_APP)
    out.paste(img, (MARGEM, MARGEM_TOPO))
    return out


def selo(img: Image.Image, letra: str) -> Image.Image:
    """Letra do painel em um quadrado arredondado, na faixa do topo do cartão."""
    img = img.copy()
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONTE, 46)
    lado = 70
    x0, y0 = MARGEM, (MARGEM_TOPO - 70) // 2
    d.rounded_rectangle((x0, y0, x0 + lado, y0 + lado), 12, fill=DESTAQUE)
    l, t, r, b = d.textbbox((0, 0), letra, font=f)
    d.text((x0 + (lado - (r - l)) / 2 - l, y0 + (lado - (b - t)) / 2 - t), letra, font=f, fill="white")
    return img


def linha(paineis: list[Image.Image], largura: int, mesma_escala: bool = False) -> list[Image.Image]:
    """Redimensiona painéis lado a lado para ocupar `largura`: com a mesma altura ou, para tabelas, com a mesma escala
    (o texto fica do mesmo tamanho em todos)."""
    util = largura - VAO * (len(paineis) - 1)
    if mesma_escala:
        s = util / sum(p.width for p in paineis)
        return [p.resize((round(p.width * s), round(p.height * s)), Image.LANCZOS) for p in paineis]
    proporcoes = [p.width / p.height for p in paineis]
    h = util / sum(proporcoes)
    return [p.resize((round(h * r), round(h)), Image.LANCZOS) for p, r in zip(paineis, proporcoes)]


def monta(linhas: list[list[tuple[str, Image.Image]]], destino: str, mesma_escala: tuple[int, ...] = ()) -> None:
    blocos = []
    for k, ln in enumerate(linhas):
        imgs = linha([moldura(p) for _, p in ln], LARGURA, k in mesma_escala)
        blocos.append([(letra, img) for (letra, _), img in zip(ln, imgs)])
    altura = sum(max(i.height for _, i in b) for b in blocos) + VAO * (len(blocos) - 1)
    fig = Image.new("RGBA", (LARGURA, altura), (255, 255, 255, 255))
    sombra = Image.new("RGBA", fig.size, (0, 0, 0, 0))
    y = 0
    for b in blocos:
        x = 0
        for letra, img in b:
            ImageDraw.Draw(sombra).rounded_rectangle((x, y + 6, x + img.width, y + img.height + 6), RAIO, fill=(0, 0, 0, 60))
            x += img.width + VAO
        y += max(i.height for _, i in b) + VAO
    fig = Image.alpha_composite(fig, sombra.filter(ImageFilter.GaussianBlur(8)))
    y = 0
    for b in blocos:
        x = 0
        for letra, img in b:
            p = arredonda(selo(img, letra))
            fig.alpha_composite(p, (x, y))
            x += img.width + VAO
        y += max(i.height for _, i in b) + VAO
    fig = fig.convert("RGB")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.save(OUT / destino, optimize=True)
    print(destino, fig.size, f"altura a 16 cm de largura: {16 * fig.height / fig.width:.1f} cm")


def main() -> None:
    # Imagem única: a captura da tela pega o topo da tabela de métricas à direita, sob "Informações"; cobre com o fundo
    tela = abre("unica_tela")
    d = ImageDraw.Draw(tela)
    info_fim = int(tela.height * 0.917)
    d.rectangle((int(tela.width * 0.335), info_fim, tela.width, tela.height), fill=FUNDO_APP)
    monta([
        [("A", tela)],
        [("B", abre("unica_ponteiro")), ("C", abre("unica_tabela"))],
    ], "cap4_interface_unica.png")

    info = abre("lote_info")
    mini = recorte_claro(abre("lote_galeria"))
    mini = mini.resize((info.width - 2 * MARGEM, round(mini.height * (info.width - 2 * MARGEM) / mini.width)), Image.LANCZOS)
    faixa = Image.new("RGB", (info.width, mini.height), FUNDO_APP)
    faixa.paste(mini, (MARGEM, 0))
    galeria = empilha([faixa, info], vao=24)
    monta([
        [("A", abre("lote_entrada")), ("B", galeria)],
        [("C", abre("lote_resumo")), ("D", abre("lote_imagens"))],
    ], "cap4_interface_lote.png", mesma_escala=(1,))


if __name__ == "__main__":
    main()
