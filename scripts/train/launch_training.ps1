# Launch Training Script in PowerShell
param (
    [ValidateSet("clothing_v5", "fashionpedia", "indofashion", "multi_dataset", "deep_fashion_vision", "polyvore_compatibility")]
    [string]$Model = "clothing_v5",
    [string]$Config = "",
    [string]$Backbone = "",
    [int]$Epochs = 0,
    [int]$BatchSize = 0,
    [int]$Samples = 0,
    [int]$Seed = 42,
    [string]$Resume = "",
    [switch]$AllowMock
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path "$ScriptDir\..\.."
Set-Location $RepoRoot

$PythonExe = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }

$CmdArgs = @("scripts/train/train_model.py", "--model", $Model, "--seed", "$Seed")
if ($Config -ne "") { $CmdArgs += @("--config", $Config) }
if ($Backbone -ne "") { $CmdArgs += @("--backbone", $Backbone) }
if ($Epochs -gt 0) { $CmdArgs += @("--epochs", "$Epochs") }
if ($BatchSize -gt 0) { $CmdArgs += @("--batch-size", "$BatchSize") }
if ($Samples -gt 0) { $CmdArgs += @("--samples", "$Samples") }
if ($Resume -ne "") { $CmdArgs += @("--resume", $Resume) }
if ($AllowMock) { $CmdArgs += "--allow-mock" }

Write-Host "Launching Model Training: $Model" -ForegroundColor Cyan
& $PythonExe @CmdArgs
