# Mantém a fila da noite (fase 9 Reinhard + fase 10 capilar 1 classe) rodando até concluir; só para com o arquivo STOP.
# Relança sozinho se a fila cair ou sair antes do fim (o runner é retomável).
# NÃO mata treinos que reduzem o lote: as referências também foram reduzidas pelo Ultralytics (ver auditar_lotes.py).
$res  = 'D:\projeto_placentas_clayton\benchmark_results'
$stop = Join-Path $res 'STOP'
$slog = 'D:\projeto_placentas_clayton\temp_ml\artigo_iser\supervisor_log.txt'
$bash = 'D:\GIT\Git\usr\bin\bash.exe'
$cmd  = 'cd /d/projeto_placentas_clayton/dev/projeto-placentas && bash scripts/artigo_iser/fila_noite.sh >> /d/projeto_placentas_clayton/temp_ml/artigo_iser/fila_noite_log.txt 2>&1'
$py   = 'D:\miniconda3\envs\PROJETO_PLACENTAS\python.exe'

function Say($m) {
    $gpu = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>$null)
    $linha = (Get-Date -Format 'dd/MM HH:mm:ss') + " [GPU em uso: $gpu] " + $m + "`r`n"
    try {
        $fs = New-Object System.IO.FileStream($slog, [System.IO.FileMode]::Append, [System.IO.FileAccess]::Write, ([System.IO.FileShare]'ReadWrite, Delete'))
        $b = [System.Text.Encoding]::UTF8.GetBytes($linha); $fs.Write($b, 0, $b.Length); $fs.Close()
    } catch { }
}
function Get-Concluidas($pad) {
    @(Get-ChildItem $res -Directory -Filter $pad -ErrorAction SilentlyContinue | Where-Object { Test-Path (Join-Path $_.FullName 'DONE') }).Count
}
function Test-FilaRodando {
    [bool](Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^(bash|python)\.exe$' -and $_.CommandLine -match 'fila_noite\.sh|benchmark\.runner run' })
}

Say 'supervisor iniciado'
$falhas = 0
while ($true) {
    if (Test-Path $stop) { Say 'STOP encontrado, encerrando'; break }
    $r = Get-Concluidas '*__reinhard__test-*'
    $c = Get-Concluidas '*__none-1c__*'
    if ($r -ge 10 -and $c -ge 6) {
        Say "fila completa (Reinhard $r/10, capilar 1 classe $c/6); auditando lotes"
        & $py -X utf8 'D:\projeto_placentas_clayton\dev\projeto-placentas\scripts\artigo_iser\auditar_lotes.py' *>> $slog
        break
    }
    if (-not (Test-FilaRodando)) {
        Say "fila parada, relançando (Reinhard $r/10, capilar 1 classe $c/6)"
        Start-Process -FilePath $bash -ArgumentList @('-c', ('"' + $cmd + '"')) -WindowStyle Minimized | Out-Null
        $falhas++
        Start-Sleep -Seconds ($(if ($falhas -gt 5) { 300 } else { 60 }))
        continue
    }
    $falhas = 0
    Start-Sleep -Seconds 60
}
