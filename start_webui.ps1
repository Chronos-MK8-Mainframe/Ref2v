<#
.SYNOPSIS
  Launch Ref2v Studio WebUI (starts tela serve on 127.0.0.1:8765 and Flask WebUI on 127.0.0.1:7860).
#>
$ErrorActionPreference = "Stop"

$Root = $PSScriptRoot
$Cache = if ($env:TELA_CACHE) { $env:TELA_CACHE } else { Join-Path $env:USERPROFILE ".cache\tela" }

$env:TELA_MODELS = $Root
$env:TELA_OUTPUT_DIR = Join-Path $Root "outputs"
$env:TELA_VRAM_BUDGET = if ($env:TELA_VRAM_BUDGET) { $env:TELA_VRAM_BUDGET } else { "4800mb" }
$env:TELA_CACHE = $Cache
$env:TELA_SPILL_DIR = Join-Path $Cache "spill"

Start-Process "http://127.0.0.1:7860"
python (Join-Path $Root "webui.py")
