# One-time setup on Windows:  powershell -ExecutionPolicy Bypass -File setup.ps1
# Installs Python 3.12 (via the Python install manager, if missing), creates .venv and installs everything.
$ErrorActionPreference = "Stop"
if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    winget install --id Python.PythonInstallManager -e --accept-source-agreements --accept-package-agreements
}
py install 3.12
py -V:3.12 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -e ".[app,dev]"
.\.venv\Scripts\python -m pytest -q
Write-Host "`nReady. Activate with: .\.venv\Scripts\Activate.ps1"
