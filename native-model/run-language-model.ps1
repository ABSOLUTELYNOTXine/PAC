$ErrorActionPreference = "Stop"

$llama = Get-Command "llama" -ErrorAction SilentlyContinue
if ($null -eq $llama) {
    throw "llama.cpp was not found. Install it with: winget install llama.cpp"
}

Write-Host "Starting PAC's local conversational model."
Write-Host "First start downloads Qwen3-1.7B Q4_K_M (about 1.28 GB)."
Write-Host "The endpoint listens only on 127.0.0.1:8080. PAC chat stays on this computer."
Write-Host "Keep this window open while playing Minecraft."

& $llama.Source serve -hf "bartowski/Qwen_Qwen3-1.7B-GGUF:Q4_K_M" --alias "pac-local" --host "127.0.0.1" --port 8080 --ctx-size 4096 --n-predict 128 --threads 6

if ($LASTEXITCODE -ne 0) {
    throw "llama.cpp exited with code $LASTEXITCODE"
}
