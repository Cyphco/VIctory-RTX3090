@echo off
rem ============================================================================
rem  VIctory-NVIDIA-Combined - Tuned for Intel Core Ultra 7 270K Plus + RTX 3090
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
if exist "%~dp0local.cmd" call "%~dp0local.cmd"
if not defined GAME_EXE if defined VICTORY_GAME_EXE set "GAME_EXE=%VICTORY_GAME_EXE%"
if not defined GAME_EXE set "GAME_EXE=%~dp0game_scarlett_master.exe"
if not exist "%GAME_EXE%" (
  echo [ERROR] game_scarlett_master.exe not found.
  echo Set VICTORY_GAME_EXE, create local.cmd with set "GAME_EXE=...", or place next to game_scarlett_master.exe.
  pause & exit /b 1
)

rem ---- RTX 3090 (24 GB) + Intel Core Ultra 7 270K Plus (24 cores) + 48 GB RAM ----
set "VICTORY_ADAPTER=RTX 3090"
set "VICTORY_PRELOAD_JOBS=16"

set "ARGS=--res 1440 --dlss quality --fg-type auto --fps 155"
set "ARGS=!ARGS! --set VICTORY_FULLSCREEN=1 --set VICTORY_REFLEX=boost --set VICTORY_TEARING=1 --set VICTORY_CARD_AWAKE=0"
set "ARGS=!ARGS! --set VICTORY_PIPELINE_SAMPLER_TABLE=1"
rem Fix glowing white sky reflections on indoor floors/glass/eyes (PR #818)
set "ARGS=!ARGS! --set VICTORY_RT_NATIVE=0 --set VICTORY_AMBIENT=1.05 --set VICTORY_AMBIENT_REFLECT=1.5 --set VICTORY_AMBIENT_REFLECT_IN=CS_TemporalResolve2_Opaque,CS_TemporalResolve1_Alpha"
rem Kemerd fast-mode pipeline switches (tuned for 24-core CPU + 24 GB RTX 3090)
set "ARGS=!ARGS! --set VICTORY_PIPELINE_WAIT_ONCE=1 --set VICTORY_PIPELINE_WAIT_BACKLOG=64 --set VICTORY_PIPELINE_SLOW_WORKERS=8"
set "ARGS=!ARGS! --set VICTORY_TEXTURE_LOOK_ONCE=1 --set VICTORY_TEXTURE_READ_AHEAD=1 --set VICTORY_STAGING_NO_ZERO=1"
set "ARGS=!ARGS! --set VICTORY_SEND_COPIED_FIND=1 --set VICTORY_FILES_BUFFERED=1"
set "ARGS=!ARGS! --set VICTORY_MEMORY_FRESH=1 --set VICTORY_MEMORY_ARENAS_AHEAD=1 --set VICTORY_MEMORY_QUIET=1"
set "ARGS=!ARGS! --set VICTORY_MEMORY_LAND_SENT=1 --set VICTORY_MEMORY_ASK_RUNS=1 --set VICTORY_MEMORY_LEAN=1"
set "ARGS=!ARGS! --set VICTORY_MEMORY_DIRTY=1 --set VICTORY_MEMORY_BUFFER_FAULTS=1 --set VICTORY_MEMORY_FAULT_PAGES=40000"
set "ARGS=!ARGS! --set VICTORY_REFRESH_PROBE_US=300 --set VICTORY_DECLARE_ACROSS_LISTS=1 --set VICTORY_REFRESH_PROBE_TEXTURES=1"
set "ARGS=!ARGS! --set VICTORY_REFRESH_SPLIT=1 --set VICTORY_WAIT_SPLIT=1 --set VICTORY_DSTORAGE_STATS=1"
set "ARGS=!ARGS! --set VICTORY_PIPELINE_PIECES=1 --set VICTORY_PIPELINE_PIECES_REFUSE_UNTRANSLATED=1 --set VICTORY_PIPELINE_PIECES_ONLY=graphics"
set "ARGS=!ARGS! --set VICTORY_REFRESH_SET=1 --set VICTORY_TITLE_WRITE_RANGE=1 --set VICTORY_UNDER_PARTS=1 --set VICTORY_SEND_THREAD=1"

echo ============================================================
echo   VIctory-NVIDIA-Combined  [RTX 3090 24GB + Core Ultra 7]
echo ============================================================
echo   Binary : %VX%
echo   Game   : %GAME_EXE%
echo   Preset : 2560x1440 Borderless ^| Series X ^| DLSS Quality
echo            FSR 3 / DLSS Frame Gen Ready (toggle in F1)
echo            Fast Mode + Reflex Boost + DXGI Tearing + Indoor Reflect Fix
echo ============================================================
echo.

"%VX%" play !ARGS! "%GAME_EXE%" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo Game exited with code %RC%.
  pause
)
exit /b %RC%