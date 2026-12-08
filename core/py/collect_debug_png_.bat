@echo off
setlocal enabledelayedexpansion

set "RAW_DIR=%~1"
if "%RAW_DIR%"=="" set "RAW_DIR=%CD%"

if not exist "%RAW_DIR%" (
    echo Cartella non trovata: "%RAW_DIR%"
    exit /b 1
)

for %%I in ("%RAW_DIR%") do set "PAGES_DIR=%%~fI"
set "DEBUG_DIR=%PAGES_DIR%\Debug"

if not exist "%DEBUG_DIR%" mkdir "%DEBUG_DIR%"

set /a count=0
for /d %%D in ("%PAGES_DIR%\*page_*") do (
    if /i not "%%~fD"=="%DEBUG_DIR%" (
        for %%F in ("%%~fD\*_debug.png") do (
            if exist "%%~fF" (
                copy /y "%%~fF" "%DEBUG_DIR%\" >nul
                set /a count+=1
            )
        )
    )
)

if %count% equ 0 (
    echo Nessun file *_debug.png trovato nelle sottocartelle "*page_000*" di "%PAGES_DIR%".
) else (
    echo Copiati %count% file *_debug.png in "%DEBUG_DIR%"
)
pause