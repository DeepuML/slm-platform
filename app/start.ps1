# Starts SLM Lens: model server on :8000 and web app on :3000, each in its own window.
# Close those two windows to stop everything.
#
# Set SLM_PYTHON / SLM_MODELS_DIR if the venv or weights live elsewhere. Get weights: python app/download_models.py
$Python = if ($env:SLM_PYTHON) { $env:SLM_PYTHON } else { "$PSScriptRoot\backend\.venv\Scripts\python.exe" }
$Models = if ($env:SLM_MODELS_DIR) { $env:SLM_MODELS_DIR } else { "$PSScriptRoot\backend\models" }   # must contain base\ and finetuned\

$here = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not (Test-Path $Python)) { Write-Error "Python venv not found: $Python"; exit 1 }
if (-not (Test-Path "$Models\finetuned\model.safetensors")) { Write-Error "Model weights not found in $Models"; exit 1 }
if (-not (Test-Path "$here\frontend\node_modules")) { Write-Error "Run 'npm install' in $here\frontend first"; exit 1 }

Start-Process powershell -ArgumentList "-NoExit", "-Command", "`$env:SLM_MODELS_DIR='$Models'; cd '$here\backend'; & '$Python' -m uvicorn main:app --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$here\frontend'; npm run dev"

Start-Sleep -Seconds 6
Start-Process "http://localhost:3000"
