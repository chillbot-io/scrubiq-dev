@echo off
REM Chief Resident Startup Script for Windows
REM Usage: start.bat [--dev]
REM   --dev  : Run in development mode (frontend on Vite dev server)
REM   (default): Run in production mode (FastAPI serves everything)

setlocal enabledelayedexpansion

echo Chief Resident - Healthcare AI Privacy Infrastructure
echo.

cd /d "%~dp0"

REM Check Python
where python >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo Error: Python is required but not installed.
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo Python: %PYTHON_VERSION%

REM Check for virtual environment
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
    echo Virtual env: activated
) else if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
    echo Virtual env: activated
) else (
    echo Warning: No virtual environment found. Using system Python.
)

REM Check required packages
python -c "import fastapi" >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo Error: FastAPI not installed. Run: pip install -r requirements.txt
    exit /b 1
)

REM Check for .env file
if not exist ".env" (
    if exist ".env.example" (
        echo Warning: No .env file found. Copy .env.example to .env and add your API key.
    )
)

REM Development or Production mode
if "%1"=="--dev" (
    echo.
    echo Starting in DEVELOPMENT mode...
    echo Backend: http://127.0.0.1:8741
    echo Frontend: http://localhost:5173 ^(Vite dev server^)
    echo.
    echo Run 'cd ui ^&^& npm run dev' in another terminal for frontend.
    echo.
    
    python -m uvicorn chief_resident.api.app:app --host 127.0.0.1 --port 8741 --reload
) else (
    REM Production mode - check for built frontend
    if not exist "ui\dist" (
        echo.
        echo Building frontend...
        
        where npm >nul 2>&1
        if %ERRORLEVEL% NEQ 0 (
            echo Error: npm is required to build frontend.
            echo Install Node.js or run with --dev flag to use Vite dev server.
            exit /b 1
        )
        
        cd ui
        call npm install
        call npm run build
        cd ..
        
        echo Frontend built successfully.
    )
    
    echo.
    echo Starting in PRODUCTION mode...
    echo Application: http://127.0.0.1:8741
    echo.
    
    REM Open browser after short delay
    start /b cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8741"
    
    REM Start backend
    python -m uvicorn chief_resident.api.app:app --host 127.0.0.1 --port 8741
)

endlocal
