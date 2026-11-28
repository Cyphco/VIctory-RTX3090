@echo off
rem ============================================================================
rem  VIctory-NVIDIA-Combined — Tuned for Intel Core Ultra 7 270K Plus + RTX 3090
rem  Hardware: 24-core Intel Hybrid (x86-64-v3) | 48 GB RAM | RTX 3090 24 GB
rem            2560x1440 @ 155 Hz | Windows 11 Pro
rem ============================================================================
setlocal EnableDelayedExpansion

rem Locate victory.exe (prefer built release binary in repo, else next to script)
set "VX=%~dp0target\release\victory.exe"
if not exist "%VX%" set "VX=%~dp0victory.exe"
if not exist "%VX%" (
  echo [ERROR] victory.exe not found. Build it first with:
  echo   cargo build --release -p victory
  pause & exit /b 1
)

rem Locate game_scarlett_master.exe
set "GAME_EXE=%~dp0game_scarlett_master.exe"
if not exist "%GAME_EXE%" set "GAME_EXE=%~dp0game_scarlett_master.exe"
if not exist "%GAME_EXE%" (
  echo [ERROR] game_scarlett_master.exe not found at:
  echo   %~dp0game_scarlett_master.exe
  echo Place this script next to your dump or edit GAME_EXE inside PLAY-RTX3090.cmd.
  pause & exit /b 1
)

rem ---- RTX 3090 (24 GB) + Intel Core Ultra 7 270K Plus (24 cores) + 48 GB RAM ----
rem Force NVIDIA RTX 3090 over Intel integrated graphics
set "VICTORY_ADAPTER=RTX 3090"
rem Keep card_awake off to avoid idle submission stutter (Kemerd PR #9)
set "VICTORY_CARD_AWAKE=0"
rem DXGI tearing for lowest latency on 155 Hz display (upstream 8fc2254)
set "VICTORY_TEARING=1"
rem NVIDIA Reflex On + Boost
set "VICTORY_REFLEX=boost"
rem Use 16 of 24 cores for shader preload so Windows stays responsive
set "VICTORY_PRELOAD_JOBS=16"

echo ============================================================
echo   VIctory-NVIDIA-Combined  [RTX 3090 24GB + Core Ultra 7]
echo ============================================================
echo   Binary : %VX%
echo   Game   : %GAME_EXE%
echo   Preset : 2560x1440 Borderless | Series X | DLSS Quality
echo            FSR 3 Frame Gen Ready (2x max, toggle in F1)
echo            Fast Mode + Reflex Boost + DXGI Tearing
echo ============================================================
echo.

"%VX%" play "%GAME_EXE%" --res 1440 --console x --dlss quality --framegen ready --fast --fps 155 %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo Game exited with code %RC%.
  pause
)
exit /b %RC%
