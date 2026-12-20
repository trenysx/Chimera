# Smoke test chat luong MoE qua llama.cpp, thinking tat qua chat template.
# Chay tu thu muc goc: powershell -ExecutionPolicy Bypass -File scripts/07_smoke_test.ps1
$ErrorActionPreference = "Stop"
chcp 65001 | Out-Null
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$exe = "tools\llama.cpp\llama-cli.exe"
$model = if ($args.Count -ge 1) { $args[0] } else { "output\qwen3-moe-4x0.6b-Q4_K_M.gguf" }

$prompts = [ordered]@{
    "vi_chat"    = "Giai thich ngan gon trong 2 cau: Tri tue nhan tao la gi?"
    "code_py"    = "Write a Python function is_prime(n) that returns True if n is prime, else False. Output only code."
    "json_tool"  = 'Trich xuat thong tin thanh JSON hop le voi 2 khoa "action" va "target" tu cau: "Mo trinh duyet Chrome ngay". Chi tra ve JSON, khong giai thich.'
    "logic_math" = "Mot cua hang co 12 qua tao, ban di 5 qua roi nhap them 8 qua. Hoi con bao nhieu qua? Tra loi ngan gon chi con so."
}

foreach ($k in $prompts.Keys) {
    Write-Host "===== $k ====="
    & $exe -m $model -ngl 99 -c 4096 -n 128 --temp 0 -st --no-display-prompt --chat-template-kwargs '{\"enable_thinking\": false}' -p $prompts[$k]
    Write-Host ""
}
