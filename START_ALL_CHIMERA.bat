@echo off
chcp 65001 >nul
title Chimera Full Rust + CUDA + Discord Bot
cd /d "%~dp0"
echo ============================================================
echo   CHIMERA FULL RUST + CUDA + DISCORD BOT
echo   1. CUDA GGUF Engine  -> http://127.0.0.1:8001
echo   2. Chimera Rust Hub  -> http://127.0.0.1:8000
echo   3. Discord Rust Bot  -> Treny Shop + Chimera AI
echo ============================================================
start "Chimera CUDA Backend" /min cmd /c "bin\llama\llama-server.exe -m models\gguf\Chimera-Gold-0.5B-Q8_0.gguf -ngl 99 -c 4096 -fa on -np 1 --host 127.0.0.1 --port 8001"
start "Chimera Rust Hub" /min cmd /c "rust_hub\target\release\chimera_rust_hub.exe"
timeout /t 3 /nobreak >nul
start "" http://127.0.0.1:8000
cd /d "%~dp0\rust_discord_bot"
"target\release\chimera_discord_bot.exe"
pause
