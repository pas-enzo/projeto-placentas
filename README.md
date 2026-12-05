# projeto placentas — histomorfometria equina

Segmentação de **microcotilédones** (YOLO26s-seg) e **capilares** (YOLO11s-seg + SAHI) em campos histológicos de placenta
equina, com interface gráfica, benchmark de modelos e os scripts que geram números, tabelas e figuras da monografia e do
artigo veterinário.

## Organização do projeto (`D:\projeto_placentas_clayton`)

Este repositório guarda **só código**. Dados, resultados e textos ficam em pastas irmãs; todos os caminhos estão em
[`caminhos.py`](caminhos.py) (a raiz pode ser trocada pela variável de ambiente `PLACENTAS_RAIZ`).

```text
D:\projeto_placentas_clayton\
├── datasets\          originais\ (180 anotadas, externas 90/150, externas anotadas), splits_por_egua\ (6 folds), legado\
├── modelos\           pre_treinados\ (ultralytics, torchvision, rfdetr), adotados\ (pesos da interface)
├── experimentos\      benchmark\ (um treino por pasta + results.csv), inferencias\, logs\
├── escritos\          monografia\, artigo_vet\ (latex, entregas_isadora, referencias), artigo_computacao\
└── repo\              este repositório
```

## Repositório

| Pasta | Papel |
|-------|-------|
| [`pipeline/`](pipeline/) | Inferência unificada: CLI e interface Gradio (FOV nativo → contagens, áreas em µm², overlays) |
| [`benchmark/`](benchmark/) | Treino e avaliação dos modelos (runner, adaptadores, métricas, configs das fases) |
| [`scripts/dados/`](scripts/dados/) | Split por égua, vistas de treino, normalização de cor |
| [`scripts/treino/`](scripts/treino/) | Filas de treino e de inferência, supervisor, auditoria do lote efetivo |
| [`scripts/analises/`](scripts/analises/) | Inferência nas imagens externas, dataset × modelo (inclusive fora do fold), seis folds, tempos |
| [`scripts/entregas/`](scripts/entregas/) | Planilhas e imagens entregues à veterinária |
| [`scripts/figuras/`](scripts/figuras/) | `monografia/`, `artigo_vet/` e `slides/`: figuras, tabelas e trechos de texto |
| [`data/splits/`](data/splits/) | Manifestos do split por égua |
| [`docs/`](docs/) | Plano do benchmark e inventário de experimentos |
| [`legado/`](legado/) | Experimentos e scripts antigos (split aleatório, RF-DETR Seg Large, v3 capilar), mantidos para rastreabilidade |
| `outputs/` | Saídas da interface e arquivos temporários (fora do git) |

## Modelos adotados

Treinados no fold principal do split por égua (teste ZAZA, validação TOSTADA); pesos em `modelos\adotados\` (procedência em
`ORIGEM.txt`). O limiar de confiança é o que maximiza o F1 na égua de validação.

| Estrutura | Modelo | Entrada | conf\* | Área |
|-----------|--------|---------|-------|------|
| Microcotilédone | YOLO26s-seg | campo esticado para 640×640 | 0.50 | ≈0.3557 µm²/px² (espaço esticado) |
| Capilar | YOLO11s-seg + SAHI | campo nativo, janelas 1380×1032, sobreposição 0.2 | 0.30 | ≈0.01137 µm²/px² (nativo) |

Calibração: barra de 50 µm = 469 px no campo nativo (4140×3096). O backend RF-DETR antigo continua disponível em
`pipeline/config.py` (`micro_backend = "rfdetr"`), com o peso em `legado/`.

## Uso

```bash
# CLI
D:\miniconda3\envs\PROJETO_PLACENTAS\python.exe -m pipeline ^
  --input caminho\para\fov_ou_pasta ^
  --output outputs\run01 ^
  --mode both

# Interface (abre em http://127.0.0.1:7860)
D:\miniconda3\envs\PROJETO_PLACENTAS\python.exe -m pipeline.app_gradio

# Benchmark: estado de uma fase
D:\miniconda3\envs\PROJETO_PLACENTAS\python.exe -m benchmark.runner status benchmark/configs/phase9_reinhard_seisfolds.yaml
```

Flags úteis da CLI: `--micro rfdetr|yolo`, `--mode micro|capilar|both`, `--micro-conf`, `--capilar-conf`, `--micro-ckpt`,
`--no-overlays`, `--device cuda:0|cpu`. Saídas: `results.csv`, `summary.json`, `overlays/*_overlay.jpg`.

Na interface, a aba **Imagem Única** mostra Original | Predição, as métricas e a predição interativa (passar o mouse destaca
a instância com número, área e confiança). A aba **Lote** gera galeria, tabela por imagem, resumo e ZIP; cada lote fica em
`outputs/app/lote/`. O cache do Gradio fica em `outputs/app/gradio_cache/`.

## O que vai no git

| Versionar | Não versionar |
|-----------|----------------|
| Código, configs, manifestos de split, READMEs | `*.pt`, `*.pth`, `**/runs/`, `outputs/` |
| Métricas leves do legado (`legado/**/benchmarks/`, `reports/`) | Dados, resultados de treino e textos (ficam fora do repositório) |
