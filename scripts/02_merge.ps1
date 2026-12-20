# Chạy merge. Merge trên CPU/RAM cũng được (fp16 4 expert ~ 5GB, máy có 15.6GB RAM).
# Chạy từ thư mục gốc dự án.

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path "output" | Out-Null

# --- Hướng A: MoE 4 expert (khuyên dùng) ---
mergekit-moe configs/moe.yaml output/qwen3-moe-4x0.6b

# --- Hướng B: merge TIES (bỏ comment để chạy) ---
# mergekit-yaml configs/ties.yaml output/qwen3-ties --copy-tokenizer --out-shard-size 1B

Write-Host "Xong. Model nam trong output/."
Write-Host "Buoc tiep theo: convert sang GGUF bang llama.cpp de chay sieu nhanh."
