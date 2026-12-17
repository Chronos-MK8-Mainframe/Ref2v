<#
.SYNOPSIS
  Pre-encode a reusable reference image/video/audio bundle into refmods/<Name>.safetensors (0 ms ref encode on reuse).
.EXAMPLE
  .\make_refmod.ps1 -Name hero -Refs @("hero_sheet.png:0.92mp")
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$Name,

    [Parameter(Mandatory = $true)]
    [string[]]$Refs
)

$ErrorActionPreference = "Stop"

$Root = $PSScriptRoot
$Cache = if ($env:TELA_CACHE) { $env:TELA_CACHE } else { Join-Path $env:USERPROFILE ".cache\tela" }

$env:TELA_MODELS = $Root
$env:TELA_VRAM_BUDGET = if ($env:TELA_VRAM_BUDGET) { $env:TELA_VRAM_BUDGET } else { "4800mb" }
$env:TELA_CACHE = $Cache
$env:TELA_SPILL_DIR = Join-Path $Cache "spill"

$TelaExe = Join-Path $env:LOCALAPPDATA "tela\bin\tela.exe"
$argsList = @("refmod", "--quant", "vae-video-enc=int8", "--vram-budget", "4800mb")
foreach ($r in $Refs) {
    $argsList += @("--ref", $r)
}
$argsList += @("-o", $Name)

$ErrorActionPreference = "Continue"
& $TelaExe @argsList
$code = $LASTEXITCODE
if ($code -ne 0) {
    exit $code
}
