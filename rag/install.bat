@echo off
echo ============================================================
echo  Car Manual RAG -- Dependency Installer (Python 3.13)
echo ============================================================
echo.

:: Step 1 — Upgrade pip
echo [1/3] Upgrading pip...
python -m pip install --upgrade pip setuptools wheel
if %errorlevel% neq 0 ( echo FAILED: pip upgrade && pause && exit /b 1 )

:: Step 2 — Install PyTorch CPU from the official PyTorch index
echo.
echo [2/3] Installing PyTorch (CPU) from pytorch.org (~250 MB)...
pip install torch --index-url https://download.pytorch.org/whl/cpu
if %errorlevel% neq 0 ( echo FAILED: torch install && pause && exit /b 1 )

:: Step 3 — Install everything else
echo.
echo [3/3] Installing remaining dependencies...
pip install -r requirements.txt --prefer-binary
if %errorlevel% neq 0 ( echo FAILED: requirements install && pause && exit /b 1 )

echo.
echo ============================================================
echo  All done! Run your app with:
echo    python rag_app.py ingest sample_manual.txt
echo ============================================================
pause
