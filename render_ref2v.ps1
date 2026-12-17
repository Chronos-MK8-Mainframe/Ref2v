<#
.SYNOPSIS
  Optimized MiniMax-H3 Ref2VA render wrapper for RTX 4050 Laptop (6 GB VRAM, 16 GB RAM).
.EXAMPLE
  .\render_ref2v.ps1 -Prompt "@my_prompt.txt" -RefImages "sheet.png" -Audio generate -Out "outputs\clip.mp4"
.EXAMPLE
  .\render_ref2v.ps1 -Prompt "@swap_prompt.txt" -RefImages "sheet.png" -GuideVideo "guide.mp4" -Audio forced -Out "outputs\swap.mp4"
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$Prompt,

    [string[]]$RefImages = @(),
    [string]$GuideVideo = "",
    [string]$RefMod = "",
    [string]$Preset = "ref2v-4050-fast",
    [string]$Size = "1280x768",
    [int]$Frames = 243,
    [ValidateSet("generate", "forced", "none")]
    [string]$Audio = "generate",
    [int]$Seed = -1,
    [string]$Out = ""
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
if (-not (Test-Path $TelaExe)) {
    throw "tela.exe not found at $TelaExe"
}

$argsList = @(
    "render",
    "--preset", $Preset,
    "--size", $Size,
    "--frames", $Frames.ToString(),
    "--audio", $Audio,
    "--seed", $Seed.ToString(),
    "--prompt", $Prompt
)

foreach ($img in $RefImages) {
    if ($img) {
        if ($img -match ":[0-9]|:(match|max|prompt)") {
            $argsList += @("--ref", $img)
        } else {
            $argsList += @("--ref", "${img}:0.92mp")
        }
    }
}

if ($GuideVideo) {
    if ($GuideVideo -match ":[0-9]|:(prompt)") {
        $argsList += @("--ref", $GuideVideo)
    } else {
        $argsList += @("--ref", "${GuideVideo}:0.23mp")
    }
}

if ($RefMod) {
    $argsList += @("--refmod", $RefMod)
}

if ($Out) {
    $argsList += @("-o", $Out)
}

$ErrorActionPreference = "Continue"
& $TelaExe @argsList
$code = $LASTEXITCODE
if ($code -ne 0) {
    exit $code
}
