# Tải base + các expert về thư mục models/
# Yêu cầu: hf CLI (pip install "huggingface_hub[hf_transfer]")
$ErrorActionPreference = "Stop"

# Console Windows mac dinh khong encode duoc tieng Viet trong duong dan -> ep UTF-8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
chcp 65001 | Out-Null

$repos = @(
    "Qwen/Qwen3-0.6B",
    "suayptalha/Qwen3-0.6B-Code-Expert",
    "suayptalha/Qwen3-0.6B-Math-Expert",
    "suayptalha/Qwen3-0.6B-Medical-Expert"
)

New-Item -ItemType Directory -Force -Path "models" | Out-Null

foreach ($repo in $repos) {
    $name = $repo.Split("/")[-1]
    Write-Host "Dang tai $repo ..."
    hf download $repo --local-dir "models/$name"
}

Write-Host "Xong. Kiem tra: Get-ChildItem models"
