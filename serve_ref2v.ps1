<#
.SYNOPSIS
  Start persistent tela HTTP server (/v1/* OpenAI-compatible) keeping Qwen3-VL KV prefix cache warm.
#>
param(
    [string]$Listen = "127.0.0.1:8765",
    [string]$Preset = "ref2v-4050-fast"
)

$ErrorActionPreference = "Stop"

$Root = $PSScriptRoot
$Cache = if ($env:TELA_CACHE) { $env:TELA_CACHE } else { Join-Path $env:USERPROFILE ".cache\tela" }

$env:TELA_MODELS = $Root
$env:TELA_OUTPUT_DIR = Join-Path $Root "outputs"
$env:TELA_VRAM_BUDGET = if ($env:TELA_VRAM_BUDGET) { $env:TELA_VRAM_BUDGET } else { "4800mb" }
$env:TELA_CACHE = $Cache
$env:TELA_SPILL_DIR = Join-Path $Cache "spill"

$TelaExe = Join-Path $env:LOCALAPPDATA "tela\bin\tela.exe"
$ErrorActionPreference = "Continue"
& $TelaExe serve --preset $Preset --listen $Listen --allow-local-paths
exit $LASTEXITCODE
