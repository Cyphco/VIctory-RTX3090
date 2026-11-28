@echo off
rem ============================================================================
rem  VIctory-NVIDIA-Combined - Native DXR 1.1 Debug + DRED Launcher (RTX 3090)
rem  Diagnostics build + VICTORY_D3D12_DEBUG=1 + VICTORY_D3D12_DRED=light
rem ============================================================================
setlocal EnableDelayedExpansion

set "VX=%~dp0target\diag\victory.exe"
if not exist "%VX%" (
  echo [ERROR] target\diag\victory.exe not found.
  pause & exit /b 1
)

if exist "%~dp0local.cmd" call "%~dp0local.cmd"
if not defined GAME_EXE if defined VICTORY_GAME_EXE set "GAME_EXE=%VICTORY_GAME_EXE%"
if not defined GAME_EXE set "GAME_EXE=%~dp0game_scarlett_master.exe"
if not exist "%GAME_EXE%" (
  echo [ERROR] game_scarlett_master.exe not found.
  echo Set VICTORY_GAME_EXE, create local.cmd with set "GAME_EXE=...", or place next to game_scarlett_master.exe.
  pause & exit /b 1
)

set "VICTORY_ADAPTER=RTX 3090"
set "VICTORY_PRELOAD_JOBS=16"

set "ARGS=--res 1440 --dlss quality --fg-type auto --fps 155"
set "ARGS=!ARGS! --set VICTORY_FULLSCREEN=1 --set VICTORY_REFLEX=boost --set VICTORY_TEARING=1 --set VICTORY_CARD_AWAKE=0"
set "ARGS=!ARGS! --set VICTORY_PIPELINE_SAMPLER_TABLE=1"
set "ARGS=!ARGS! --set VICTORY_RT_NATIVE=0 --set VICTORY_BVH_HOOK=1 --set VICTORY_NATIVE_BVH=1 --set VICTORY_NATIVE_BVH_BATCH=1 --set VICTORY_NATIVE_BVH_REFIT=1"
set "ARGS=!ARGS! --set VICTORY_NATIVE_GLASS=1 --set VICTORY_NATIVE_SHADOW=1 --set VICTORY_NATIVE_RAYS=1 --set VICTORY_HEAP_VIEW_ADDRESS=1 --set VICTORY_MASK_ELSEWHERE=1 --set VICTORY_RT_RESOLVE=1"
set "ARGS=!ARGS! --set VICTORY_ALLOCATOR_TRIM=1 --set VICTORY_BUDGET_PACK=1 --set VICTORY_SLOT_EVICT=1"
set "ARGS=!ARGS! --set VICTORY_MEMORY_DIRTY=1 --set VICTORY_MEMORY_LEAN=1 --set VICTORY_MEMORY_QUIET=1 --set VICTORY_MEMORY_ASK_RUNS=1 --set VICTORY_MEMORY_ARENAS_AHEAD=1 --set VICTORY_MEMORY_BUFFER_FAULTS=1 --set VICTORY_MEMORY_NEAR=1"
set "ARGS=!ARGS! --set VICTORY_D3D12_DEBUG=1 --set VICTORY_D3D12_DRED=light --set VICTORY_WARMUP_RESTART=0"
set "ARGS=!ARGS! --set VICTORY_REFRESH_SET=1 --set VICTORY_TITLE_WRITE_RANGE=1 --set VICTORY_DECLARE_ACROSS_LISTS=1 --set VICTORY_REFRESH_PROBE_US=150 --set VICTORY_REFRESH_PROBE_TEXTURES=1 --set VICTORY_TEXTURE_LOOK_ONCE=1 --set VICTORY_WIDE_THREADS=12 --set VICTORY_THIN_THREADS=12 --set VICTORY_PORT_CONSTANTS=1 --set VICTORY_TITLE_SUBMIT_MERGE=1"

echo ============================================================
echo   VIctory-NVIDIA-Combined  [RTX 3090 DXR 1.1 + D3D12 Debug + DRED Light]
echo ============================================================
echo   Binary : %VX%
echo   Game   : %GAME_EXE%
echo   Preset : 2560x1440 Borderless ^| Series X ^| DLSS Quality
echo            D3D12 Debug Layer + DRED Light Diagnostics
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
