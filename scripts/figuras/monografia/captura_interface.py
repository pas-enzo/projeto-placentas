"""Captura a interface Gradio em alta resolução (Edge headless via Playwright, densidade 2x).

Pré-requisito: a interface rodando em http://127.0.0.1:7860 (python -m pipeline.app_gradio).
Saída: um PNG por bloco da tela em escritos/monografia/capturas_interface/hd/, usados por scripts/figuras/monografia/figuras_interface.py.

    python -X utf8 scripts/figuras/monografia/captura_interface.py
"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Page, sync_playwright

URL = "http://127.0.0.1:7860/?__theme=dark"
CAMPOS = Path(r"D:\projeto_placentas_clayton\escritos\monografia\capturas_interface\campos")
OUT = Path(r"D:\projeto_placentas_clayton\escritos\monografia\capturas_interface\hd")
UNICA = "ZAZA-B_007.jpg"
LOTE = ["ZAZA-B_004.jpg", "ZAZA-B_007.jpg", "ZAZA-B_011.jpg"]
MARGEM = 14  # px CSS em volta de cada recorte


def visivel(loc):
    for i in range(loc.count()):
        if loc.nth(i).bounding_box():
            return loc.nth(i)
    raise RuntimeError(f"nada visível para {loc}")


def entrada_arquivo(page: Page):
    """O <input type=file> do Gradio fica oculto; pega o da aba aberta."""
    return visivel(page.locator("[role=tabpanel]")).locator("input[type=file]").first


def bloco(page: Page, rotulo: str):
    """Caixa (coordenadas da página) do componente Gradio cujo rótulo é `rotulo`."""
    span = visivel(page.get_by_text(rotulo, exact=True))
    blk = span.locator("xpath=ancestor::*[contains(concat(' ', normalize-space(@class), ' '), ' block ')][1]")
    return caixa(page, blk)


def caixa(page: Page, loc):
    loc.scroll_into_view_if_needed()
    b = loc.bounding_box()
    sx, sy = page.evaluate("[window.scrollX, window.scrollY]")
    return {"x": b["x"] + sx, "y": b["y"] + sy, "w": b["width"], "h": b["height"]}


def recorta(page: Page, nome: str, caixas: list[dict]) -> None:
    x0 = min(c["x"] for c in caixas) - MARGEM
    y0 = min(c["y"] for c in caixas) - MARGEM
    x1 = max(c["x"] + c["w"] for c in caixas) + MARGEM
    y1 = max(c["y"] + c["h"] for c in caixas) + MARGEM
    page.screenshot(path=str(OUT / f"{nome}.png"), full_page=True,
                    clip={"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0})
    print("ok", nome)


ESCOLHE_INSTANCIA = """
() => {
  const svg = [...document.querySelectorAll('.hv-svg')].find(s => s.getBoundingClientRect().width > 0);
  const W = +svg.dataset.w, H = +svg.dataset.h;
  const cand = [...svg.querySelectorAll('.hv-micro')].map(p => ({p, b: p.getBBox()}))
    .filter(o => { const cx = o.b.x + o.b.width / 2, cy = o.b.y + o.b.height / 2;
                   return cx > W * 0.25 && cx < W * 0.75 && cy > H * 0.25 && cy < H * 0.75; })
    .sort((a, b) => b.b.width * b.b.height - a.b.width * a.b.height);
  const alvo = cand[Math.min(1, cand.length - 1)];
  const b = alvo.b, w = Math.min(W, Math.max(b.width, b.height) * 3.2), h = w * H / W;
  const x = Math.max(0, Math.min(W - w, b.x + b.width / 2 - w * 0.42));
  const y = Math.max(0, Math.min(H - h, b.y + b.height / 2 - h / 2));
  svg.setAttribute('viewBox', `${x} ${y} ${w} ${h}`);
  svg.scrollIntoView({block: 'center'});
  const m = alvo.p.getScreenCTM(), pt = svg.createSVGPoint();
  for (let k = 0; k <= 40; k++) {
    const r = k / 40 * 0.45, a = k * 2.4;
    pt.x = b.x + b.width / 2 + Math.cos(a) * r * b.width;
    pt.y = b.y + b.height / 2 + Math.sin(a) * r * b.height;
    if (alvo.p.isPointInFill(pt)) { const s = pt.matrixTransform(m); return [s.x, s.y]; }
  }
  return null;
}
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        nav = p.chromium.launch(channel="msedge", headless=True)
        page = nav.new_page(viewport={"width": 1560, "height": 950}, device_scale_factor=2.4, color_scheme="dark")
        page.goto(URL)
        page.get_by_role("heading", name="Histomorfometria Placentária Equina").wait_for()

        # ---------------- aba Imagem Única
        entrada_arquivo(page).set_input_files(str(CAMPOS / UNICA))
        page.wait_for_timeout(1500)
        visivel(page.get_by_role("button", name="Rodar Inferência")).click()
        page.get_by_text("YOLO26s-seg", exact=True).first.wait_for(state="visible", timeout=600_000)
        page.wait_for_timeout(1500)
        titulo = caixa(page, page.get_by_role("heading", name="Histomorfometria Placentária Equina"))
        recorta(page, "unica_tela", [titulo, bloco(page, "Informações"), bloco(page, "Predição (overlay)"), bloco(page, "Tipo de análise"),
                                     caixa(page, visivel(page.get_by_role("button", name="Rodar Inferência")))])
        recorta(page, "unica_tabela", [bloco(page, "Métricas"), caixa(page, visivel(page.get_by_role("button", name="Baixar tudo (ZIP)"))),
                                       bloco(page, "Arquivos individuais (results.csv, instances.csv, annotations.coco.json)")])
        alvo = page.evaluate(ESCOLHE_INSTANCIA)
        page.wait_for_timeout(500)
        page.mouse.move(alvo[0] - 30, alvo[1] - 30)
        page.mouse.move(alvo[0], alvo[1], steps=8)
        page.wait_for_timeout(400)
        svg = visivel(page.locator(".hv-svg"))
        svg.screenshot(path=str(OUT / "unica_ponteiro.png"))
        print("ok unica_ponteiro")

        # ---------------- aba Lote
        page.mouse.move(5, 5)
        page.get_by_role("tab", name="Lote").click()
        page.wait_for_timeout(800)
        entrada_arquivo(page).set_input_files([str(CAMPOS / f) for f in LOTE])
        page.wait_for_timeout(1500)
        visivel(page.get_by_role("button", name="Rodar Lote")).click()
        page.get_by_text("Contagem total", exact=True).first.wait_for(state="visible", timeout=900_000)
        page.wait_for_timeout(2000)
        entrada = caixa(page, visivel(page.get_by_text("FOVs nativos", exact=True)).locator(
            "xpath=ancestor::*[contains(concat(' ', normalize-space(@class), ' '), ' block ')][1]"))
        recorta(page, "lote_entrada", [entrada, caixa(page, visivel(page.get_by_role("button", name="Rodar Lote"))),
                                       caixa(page, visivel(page.get_by_role("button", name="Limpar")))])
        # galeria: do topo do bloco ao fim da primeira fileira de miniaturas (a terceira imagem fica abaixo, com rolagem)
        visivel(page.get_by_text("Overlays (original | predição)", exact=True)).scroll_into_view_if_needed()
        page.wait_for_function("() => [...document.querySelectorAll('button img')].filter(i => i.getBoundingClientRect().width > 0)"
                               ".every(i => i.complete && i.naturalWidth > 0)", timeout=60_000)
        page.wait_for_timeout(2500)
        gal = bloco(page, "Overlays (original | predição)")
        itens = [caixa(page, b) for b in visivel(page.get_by_text("Overlays (original | predição)", exact=True)).locator(
            "xpath=ancestor::*[contains(concat(' ', normalize-space(@class), ' '), ' block ')][1]").locator("button:has(img)").all()
            if b.bounding_box()]
        topo = min(i["y"] for i in itens)
        fim = max(i["y"] + i["h"] for i in itens if abs(i["y"] - topo) < 5)
        recorta(page, "lote_galeria", [{"x": gal["x"], "y": gal["y"], "w": gal["w"], "h": fim - gal["y"] - 4}])
        recorta(page, "lote_info", [bloco(page, "Informações")])
        recorta(page, "lote_resumo", [bloco(page, "Métricas do lote")])
        recorta(page, "lote_imagens", [bloco(page, "Métricas por imagem"), caixa(page, visivel(page.get_by_role("button", name="Baixar tudo (ZIP)"))),
                                       bloco(page, "Arquivos individuais (results.csv, instances.csv, annotations.coco.json)")])
        nav.close()


if __name__ == "__main__":
    main()
