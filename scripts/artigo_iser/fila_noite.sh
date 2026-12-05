#!/usr/bin/env bash
# Fila da noite (2026-11-25): fase 9 (Reinhard nos 5 folds restantes) e, depois, fase 10 (capilar só com a classe Capilar).
# Retomável: o runner pula execuções concluídas. Parar: criar o arquivo STOP em D:\projeto_placentas_clayton\benchmark_results.
# Lote: igual ao dos modelos de referência, 8 com a redução automática do Ultralytics em caso de falta de memória
# (as referências também foram reduzidas assim; o lote efetivo é conferido depois por scripts/artigo_iser/auditar_lotes.py).
cd /d/projeto_placentas_clayton/dev/projeto-placentas || exit 1
export PYTHONIOENCODING=utf-8
PY=/d/miniconda3/envs/PROJETO_PLACENTAS/python.exe
RES=D:/projeto_placentas_clayton/benchmark_results
STOP=/d/projeto_placentas_clayton/benchmark_results/STOP

echo "=== $(date '+%d/%m %H:%M:%S') INICIO fila da noite"
[ -e "$STOP" ] && { echo "STOP encontrado: saindo"; exit 0; }
echo "=== $(date '+%d/%m %H:%M:%S') fase 9 (Reinhard)"
$PY -X utf8 -m benchmark.runner run benchmark/configs/phase9_reinhard_seisfolds.yaml --results "$RES"
[ -e "$STOP" ] && { echo "STOP encontrado: saindo antes da fase 10"; exit 0; }
echo "=== $(date '+%d/%m %H:%M:%S') vistas capilar_tiles3x3_1c"
$PY -X utf8 scripts/data/build_view_capilar_1c.py || { echo "ERRO nas vistas 1c"; exit 1; }
echo "=== $(date '+%d/%m %H:%M:%S') fase 10 (capilar so com a classe Capilar)"
$PY -X utf8 -m benchmark.runner run benchmark/configs/phase10_capilar_1classe.yaml --results "$RES"
echo "=== $(date '+%d/%m %H:%M:%S') FILA DA NOITE COMPLETA"
