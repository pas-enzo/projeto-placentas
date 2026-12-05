# Scripts

Rodar sempre da raiz do repositório, com o ambiente do projeto:
`D:\miniconda3\envs\PROJETO_PLACENTAS\python.exe -X utf8 scripts/<pasta>/<script>.py`. Caminhos em [`../caminhos.py`](../caminhos.py).

| Pasta | Conteúdo |
|-------|----------|
| `dados/` | Split por égua (`make_split.py`, `verify_split.py`), vistas de treino e normalização de cor (`build_views.py`, `build_view_capilar_1c.py`, `regenerar_nativos.py`), utilitários antigos de split/tiling |
| `treino/` | Filas noturnas (`fila_*.sh`), `supervisor_fila.ps1` (relança a fila se cair), `auditar_lotes.py` (lote efetivo nos checkpoints), filas de inferência (`rodar_*.sh`) |
| `analises/` | `fluxo.py` (imagens externas, variantes de normalização), `dataset_vs_modelo.py` (180 anotadas × modelo, inclusive `OOF_*` fora do fold), `resultados_seisfolds.py`, comparações (`comparar_capilar_1c*.py`), tempos |
| `entregas/` | Planilhas e imagens para a veterinária (`exportar_entrega_*.py`, `exportar_medidas_anotadas_novas.py`) |
| `figuras/monografia/` | Figuras, tabelas e capturas da interface da monografia |
| `figuras/artigo_vet/` | Figuras, tabelas, Results e bibliografia do artigo veterinário |
| `figuras/slides/` | Figuras de apresentação |

Scripts antigos (split aleatório, validação do pipeline v2/v3) estão em `../legado/scripts/`.
