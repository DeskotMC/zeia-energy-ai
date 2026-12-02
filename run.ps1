<#
.SYNOPSIS
    Activa el entorno virtual (.venv) e inicia el servidor FastAPI de Zeia Energy AI.

.EXAMPLE
    .\run.ps1
    .\run.ps1 -Port 8001 -Reload
#>

param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [switch]$Reload
)

$ErrorActionPreference = "Stop"

# Asegurar ejecución desde la raíz del proyecto
Set-Location -Path $PSScriptRoot

$venvActivate = Join-Path $PSScriptRoot ".venv\Scripts\Activate.ps1"
$uvicornExe   = Join-Path $PSScriptRoot ".venv\Scripts\uvicorn.exe"

if (-not (Test-Path $venvActivate)) {
    Write-Host "[ERROR] No se encontró el entorno virtual en '.venv'." -ForegroundColor Red
    Write-Host "Ejecuta primero:" -ForegroundColor Yellow
    Write-Host "  python -m venv .venv"
    Write-Host "  .\.venv\Scripts\Activate.ps1"
    Write-Host "  pip install -r backend/requirements.txt"
    exit 1
}

Write-Host ">> Activando entorno virtual (.venv)..." -ForegroundColor Cyan
& $venvActivate

if (-not (Test-Path $uvicornExe)) {
    Write-Host "[ERROR] 'uvicorn' no está instalado en .venv. Ejecuta: pip install -r backend/requirements.txt" -ForegroundColor Red
    exit 1
}

# Si el puerto solicitado está ocupado, buscar automáticamente el siguiente puerto libre
function Test-PortInUse([string]$TargetHost, [int]$TargetPort) {
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $async = $client.BeginConnect($TargetHost, $TargetPort, $null, $null)
        $connected = $async.AsyncWaitHandle.WaitOne(200, $false)
        if ($connected) {
            $client.EndConnect($async)
            $client.Close()
            return $true
        }
        $client.Close()
        return $false
    } catch {
        return $false
    }
}

$originalPort = $Port
while (Test-PortInUse -TargetHost $BindHost -TargetPort $Port) {
    $Port++
}
if ($Port -ne $originalPort) {
    Write-Host "[AVISO] El puerto $originalPort ya estaba ocupado. Usando el puerto libre $Port." -ForegroundColor Yellow
}

$uvicornArgs = @("backend.app.main:app", "--host", $BindHost, "--port", "$Port")
if ($Reload) {
    $uvicornArgs += "--reload"
}

Write-Host ">> Iniciando Zeia Energy AI API en http://${BindHost}:${Port}" -ForegroundColor Green
Write-Host ">> Documentación Swagger UI:     http://${BindHost}:${Port}/docs" -ForegroundColor Green
Write-Host ">> Presiona Ctrl+C para detener el servidor.`n" -ForegroundColor DarkGray

& $uvicornExe @uvicornArgs
