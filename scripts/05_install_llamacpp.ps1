# Tai llama.cpp prebuilt (CUDA 12.4 + cudart) va giai nen vao tools/llama.cpp
# Chay tu thu muc goc du an: powershell -ExecutionPolicy Bypass -File scripts/05_install_llamacpp.ps1
$ErrorActionPreference = "Stop"

$tag = "b12977"
$root = Split-Path -Parent $PSScriptRoot
$tools = Join-Path $root "tools\llama.cpp"
New-Item -ItemType Directory -Force -Path $tools | Out-Null

$base = "https://github.com/ggml-org/llama.cpp/releases/download/$tag"
$files = @(
    "llama-$tag-bin-win-cuda-12.4-x64.zip",
    "cudart-llama-bin-win-cuda-12.4-x64.zip",
    "llama-$tag-bin-win-cpu-x64.zip"
)

foreach ($f in $files) {
    $zip = Join-Path $tools $f
    if (-not (Test-Path $zip)) {
        Write-Host "Dang tai $f ..."
        curl.exe -L --retry 3 --retry-delay 2 -o $zip "$base/$f"
        if ($LASTEXITCODE -ne 0) { throw "Tai that bai: $f" }
    }
    Write-Host "Giai nen $f ..."
    Expand-Archive -Path $zip -DestinationPath $tools -Force
}

Write-Host "Xong. Kiem tra:"
Get-ChildItem $tools -Filter *.exe | Select-Object -First 10 Name
