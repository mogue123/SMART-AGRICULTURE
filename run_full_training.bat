@echo off
REM Entrainement complet : toutes les epoques (pas de SMARTAGRI_QUICK_TRAIN)
cd /d "%~dp0"
set SMARTAGRI_QUICK_TRAIN=
echo [%date% %time%] Demarrage entrainement complet >> training_full.log
c:\venv-smartagri\Scripts\python.exe run_training_nb_cells.py >> training_full.log 2>&1
echo [%date% %time%] Termine code %ERRORLEVEL% >> training_full.log
