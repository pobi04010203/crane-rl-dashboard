@echo off
setlocal EnableExtensions
chcp 65001 >nul

echo.
echo ================================================
echo   Crane RL Dashboard - Update from GitHub
echo ================================================
echo [INFO] Fetching latest version...
echo.

git -C "%~dp0." pull origin main

if errorlevel 1 (
  echo.
  echo [ERROR] Update failed. Check your internet connection.
  pause
  exit /b 1
)

echo [OK] Update complete!
echo.

echo [INFO] Stopping old server (port 8765)...
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8765 " ^| findstr "LISTENING"') do (
  taskkill /PID %%p /F >nul 2>nul
)
echo [INFO] Old server stopped.
echo.

call "%~dp0Start.bat"
