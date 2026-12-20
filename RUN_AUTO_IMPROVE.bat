@echo off
chcp 65001 >nul
title Chimera Continuous Self-Improvement & Purification
cd /d "%~dp0"
echo ============================================================
echo   CHIMERA CONTINUOUS EVOLUTION CYCLE
echo   1. Huan luyen LoRA tu data/golden_dataset.jsonl
echo   2. Loc bo tham so sai (Gradient Masking + SVD Denoising)
echo   3. Kiem dinh Luat 6 & Luu log tien hoa
echo ============================================================
python -u "src\auto_improve.py"
pause
