@echo off
rem ============================================================================
rem  VIctory-NVIDIA-Combined - Native RT (software BVH; RayQuery WIP) Test Launcher (RTX 3090)
rem  Clean stable baseline + Hardware DXR 1.1 BLAS/TLAS + RayQuery
rem ============================================================================
setlocal EnableDelayedExpansion

set "VX=%~dp0target\release\victory.exe"
if not exist "%VX%" set "VX=%~dp0victory.exe"
if not exist "%VX%" (
  echo [ERROR] victory.exe not found.
  pause & exit /b 1
)

set "GAME_EXE=%~dp0game_scarlett_master.exe"
if not exist "%GAME_EXE%" set "GAME_EXE=%~dp0game_scarlett_master.exe"
if not exist "%GAME_EXE%" (
  echo [ERROR] game_scarlett_master.exe not found.
  pause & exit /b 1
)

set "VICTORY_ADAPTER=RTX 3090"
set "VICTORY_PRELOAD_JOBS=16"

set "ARGS=--res 1440 --dlss quality --fg-type auto --fps 155"
set "ARGS=!ARGS! --set VICTORY_FULLSCREEN=1 --set VICTORY_REFLEX=boost --set VICTORY_TEARING=1 --set VICTORY_CARD_AWAKE=0"
set "ARGS=!ARGS! --set VICTORY_PIPELINE_SAMPLER_TABLE=1"
set "ARGS=!ARGS! --set VICTORY_RT_NATIVE=1 --set VICTORY_NATIVE_BVH=1 --set VICTORY_NATIVE_RAYS=1 --set VICTORY_MEMORY_CARD_MB=8192 --set VICTORY_MEMORY_FAULT_PAGES=40000"

echo ============================================================
echo   VIctory-NVIDIA-Combined  [RTX 3090 DXR 1.1 RayQuery]
echo ============================================================
echo   Binary : %VX%
echo   Game   : %GAME_EXE%
echo   Preset : 2560x1440 Borderless ^| Series X ^| DLSS Quality
echo            Clean Baseline + Native RT (software BVH; RayQuery WIP)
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