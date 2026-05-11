@echo off
REM Lance Streamlit avec le Python ou TensorFlow est valide (venv court).
REM Ordre : %USERPROFILE%\sa_venv puis C:\venv-smartagri (ancien), sinon Python du PATH.
cd /d "%~dp0"

set "PY="
if exist "%USERPROFILE%\sa_venv\Scripts\python.exe" set "PY=%USERPROFILE%\sa_venv\Scripts\python.exe"
if not defined PY if exist "C:\venv-smartagri\Scripts\python.exe" set "PY=C:\venv-smartagri\Scripts\python.exe"

if defined PY (
  echo [SmartAgri] Python : %PY%
  "%PY%" -m streamlit run smartagri_front.py %*
) else (
  echo [SmartAgri] Aucun venv trouve : %USERPROFILE%\sa_venv ni C:\venv-smartagri
  echo Creation recommandee :
  echo   python -m venv %%USERPROFILE%%\sa_venv
  echo   %%USERPROFILE%%\sa_venv\Scripts\pip install tensorflow streamlit pandas numpy requests Pillow certifi urllib3 kagglehub
  echo.
  echo Lancement avec le Python par defaut ^(TensorFlow peut echouer : tensorflow.python^).
  python -m streamlit run smartagri_front.py %*
)
