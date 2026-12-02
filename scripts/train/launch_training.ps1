# Launch Training Script in PowerShell
param (
    [string]$Model = "indofashion",
    [int]$Epochs = 3,
    [int]$BatchSize = 32,
    [int]$Samples = 300,
    [int]$Seed = 42
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path "$ScriptDir\..\.."
Set-Location $RepoRoot

Write-Host "Launching Model Training: $Model (Epochs: $Epochs, BatchSize: $BatchSize, Samples: $Samples)" -ForegroundColor Cyan
.\.venv\Scripts\python.exe scripts/train/train_model.py --model $Model --epochs $Epochs --batch-size $BatchSize --samples $Samples --seed $Seed
