$ErrorActionPreference = "Stop"

$hostAddress = if ($env:PAC_LANGUAGE_HOST) { $env:PAC_LANGUAGE_HOST } else { "127.0.0.1" }
$port = if ($env:PAC_LANGUAGE_PORT) { [int]$env:PAC_LANGUAGE_PORT } else { 8080 }
$healthUri = "http://$($hostAddress):$($port)/health"
$model = "bartowski/Qwen_Qwen3-1.7B-GGUF:Q4_K_M"

try {
    $health = Invoke-WebRequest -Uri $healthUri -TimeoutSec 2 -UseBasicParsing
    if ($health.StatusCode -eq 200) {
        Write-Host "PAC language server is already ready."
        exit 0
    }
} catch {
    # No server is listening yet. Continue with local startup.
}

$server = Get-Command "llama-server" -ErrorAction SilentlyContinue
if ($null -ne $server) {
    Write-Host "Starting llama-server with $model on $hostAddress and port $port."
    & $server.Source -hf $model --alias "pac-local" --host $hostAddress --port $port --ctx-size 4096 --threads 6
    if ($LASTEXITCODE -ne 0) { throw "llama-server exited with code $LASTEXITCODE." }
    exit 0
}

$llama = Get-Command "llama" -ErrorAction SilentlyContinue
if ($null -ne $llama) {
    Write-Host "Starting the llama CLI server with $model on $hostAddress and port $port."
    & $llama.Source serve -hf $model --alias "pac-local" --host $hostAddress --port $port --ctx-size 4096 --n-predict 192 --threads 6
    if ($LASTEXITCODE -ne 0) { throw "llama serve exited with code $LASTEXITCODE." }
    exit 0
}

Write-Error "llama.cpp was not found. Install it once with: winget install llama.cpp"
exit 2
