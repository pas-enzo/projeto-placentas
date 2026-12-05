"""Todos os caminhos do projeto num lugar só.

Estrutura de D:\\projeto_placentas_clayton (reorganizada em 2026-12-05):

    datasets\\      imagens e anotações (originais, splits por égua, legado)
    modelos\\       pesos pré-treinados e pesos adotados pela interface
    experimentos\\  tudo que é gerado rodando código (treinos, inferências, logs)
    escritos\\      monografia, artigo veterinário, artigo de computação, referências
    repo\\          este repositório (só código)

A raiz pode ser trocada pela variável de ambiente PLACENTAS_RAIZ (ex.: outro disco).
Uso:  from caminhos import BENCHMARK, FOLD_PRINCIPAL, ...
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent
RAIZ = Path(os.environ.get("PLACENTAS_RAIZ", r"D:\projeto_placentas_clayton"))

# ---------------------------------------------------------------- datasets
DATASETS = RAIZ / "datasets"
ORIGINAIS = DATASETS / "originais"
ANOTADOS_180 = ORIGINAIS / "anotados_180_roboflow"            # export Roboflow das 180 lâminas (fonte dos splits)
EXTERNAS_90 = ORIGINAIS / "externas_90_coloracao_antiga"       # 90 imagens externas, coloração antiga (run1)
EXTERNAS_150 = ORIGINAIS / "externas_150_coloracao_boa"        # 150 imagens externas, coloração boa (run2)
EXTERNAS_ANOTADAS = ORIGINAIS / "externas_anotadas_roboflow"   # export Roboflow com as externas anotadas
SPLITS = DATASETS / "splits_por_egua"                          # 6 folds: native, native_<norm>, vistas de treino
FOLD_PRINCIPAL = SPLITS / "test-ZAZA_val-TOSTADA"
DATASETS_LEGADO = DATASETS / "legado"
V2_YOLO = DATASETS_LEGADO / "dataset_v2_ready_for_yolo"
V2_COCO = DATASETS_LEGADO / "dataset_v2_coco_rf_detr"
V31_TILED = DATASETS_LEGADO / "dataset_v3.1_yolo11_tiled_3x3"
V31_TILED_MACENKO = DATASETS_LEGADO / "dataset_v3.1_yolo11_tiled_3x3_macenko"

# ---------------------------------------------------------------- modelos
MODELOS = RAIZ / "modelos"
PRE_TREINADOS = MODELOS / "pre_treinados"
PESOS_ULTRALYTICS = PRE_TREINADOS / "ultralytics"
PESOS_TORCHVISION = PRE_TREINADOS / "torchvision"
PESOS_RFDETR = PRE_TREINADOS / "rfdetr"
ADOTADOS = MODELOS / "adotados"                                # pesos usados pela interface (ORIGEM.txt)

# ---------------------------------------------------------------- experimentos
EXPERIMENTOS = RAIZ / "experimentos"
BENCHMARK = EXPERIMENTOS / "benchmark"                         # uma pasta por treino + results.csv
QUARENTENA = EXPERIMENTOS / "benchmark_quarentena"
INFERENCIAS = EXPERIMENTOS / "inferencias"
INF_EXTERNAS_90 = INFERENCIAS / "externas_90"                  # antigo temp_ml/artigo_iser/run1
INF_EXTERNAS_150 = INFERENCIAS / "externas_150"                # antigo run2
INF_180_VS_MODELO = INFERENCIAS / "anotadas_180_vs_modelo"     # antigo dataset_vs_modelo
INF_180_OOF = INFERENCIAS / "anotadas_180_oof_regioes"         # antigo oof_regioes
SMOKE = INFERENCIAS / "testes_smoke"
LOGS = EXPERIMENTOS / "logs"

# ---------------------------------------------------------------- escritos
ESCRITOS = RAIZ / "escritos"
MONOGRAFIA = ESCRITOS / "monografia"
MONOGRAFIA_LATEX = MONOGRAFIA / "latex"                        # antigo D:\Downloads\projeto_tcc_enzo_template_correto\graduacao
MONOGRAFIA_FIGS = MONOGRAFIA_LATEX / "figs"
MONOGRAFIA_CAPITULOS = MONOGRAFIA_LATEX / "chapters"
MONOGRAFIA_DADOS = MONOGRAFIA / "dados"                        # tabelas intermediárias dos capítulos (antigo temp_ml/tcc)
CAPTURAS_GUI = MONOGRAFIA / "capturas_interface"               # antigo temp_ml/prints_gui
ARTIGO_VET = ESCRITOS / "artigo_vet"
ARTIGO_VET_LATEX = ARTIGO_VET / "latex"                        # antigo temp_ml/artigo_iser/artigo
ARTIGO_VET_FIGS = ARTIGO_VET_LATEX / "figs"
ARTIGO_VET_DADOS = ARTIGO_VET / "dados"                        # números e figuras auxiliares do artigo
ENTREGAS = ARTIGO_VET / "entregas_isadora"
ARTIGO_COMPUTACAO = ESCRITOS / "artigo_computacao"

# ---------------------------------------------------------------- repositório
SAIDAS_APP = REPO / "outputs"                                  # saídas da interface (fora do git)
LEGADO = REPO / "legado"
