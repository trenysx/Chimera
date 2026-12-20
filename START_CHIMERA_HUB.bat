@echo off
chcp 65001 >nul
title Chimera-0.5B Multi-Skill AI Chat Hub
cd /d "%~dp0"
echo ============================================================
echo   CHIMERA-0.5B MULTI-SKILL AI CHAT HUB (100%% LOCAL)
echo   Web UI : http://127.0.0.1:8000
echo   API    : http://127.0.0.1:8000/v1 (OpenAI Compatible)
echo ============================================================
echo Dang khoi dong Thalamus Router va cac chuyen gia 0.5B...
start "" cmd /c "timeout /t 14 /nobreak >nul && start http://127.0.0.1:8000"
python -u "hub\server.py"
pause
