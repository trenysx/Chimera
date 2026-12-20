@echo off
chcp 65001 >nul
title Chimera Rust + CUDA GGUF Hub (100+ tok/s)
cd /d "%~dp0"
echo ============================================================
echo   CHIMERA RUST HUB + LLAMA.CPP CUDA 12.4 (100+ tok/s)
echo   Web UI : http://127.0.0.1:8000
echo   Backend: http://127.0.0.1:8001 (Chimera-Gold-0.5B Q8_0 on RTX 3050)
echo ============================================================
start "Chimera CUDA Backend" /min cmd /c "bin\llama\llama-server.exe -m models\gguf\Chimera-Gold-0.5B-Q8_0.gguf -ngl 99 -c 4096 -fa on -np 1 --host 127.0.0.1 --port 8001"
start "" cmd /c "timeout /t 4 /nobreak >nul && start http://127.0.0.1:8000"
"rust_hub\target\release\chimera_rust_hub.exe"
pause
