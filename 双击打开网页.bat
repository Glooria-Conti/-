@echo off
rem ==================================================================
rem  ETF Momentum Rotation - one click launcher (Windows)
rem
rem  How to use: double click this file after downloading the repo.
rem    first run : installs dependencies into your user Python
rem                (a few minutes, needs internet)
rem    later runs: starts in a few seconds
rem
rem  Keep the window open while using the web page.
rem  Closing the window stops the local web server.
rem
rem  macOS / Linux users: see README, run `streamlit run app.py`.
rem ==================================================================
setlocal
cd /d "%~dp0"
title ETF Momentum Rotation

if not exist "app.py" goto err_app

rem ---------------- 1. find a Python 3 interpreter ----------------
set "PY="
python -c "import sys;raise SystemExit(0 if sys.version_info[0]==3 else 1)" >nul 2>nul
if not errorlevel 1 set "PY=python"
if defined PY goto py_ready
py -3 -c "import sys;raise SystemExit(0 if sys.version_info[0]==3 else 1)" >nul 2>nul
if not errorlevel 1 set "PY=py -3"
:py_ready
if not defined PY goto err_python
echo Using Python launcher: %PY%

rem ---------------- 2. dependencies already there? ----------------
%PY% -c "import streamlit, pandas, matplotlib, openpyxl" >nul 2>nul
if not errorlevel 1 goto run

rem ---------------- 3. make sure pip exists ----------------
rem Some Python builds (portable / store / minimal) ship without pip.
rem ensurepip bootstraps it from the wheels bundled inside Python.
%PY% -m pip --version >nul 2>nul
if not errorlevel 1 goto have_pip
echo Bootstrapping pip - please wait ...
%PY% -m ensurepip --upgrade
:have_pip
%PY% -m pip --version >nul 2>nul
if errorlevel 1 goto err_pip

rem ---------------- 4. install dependencies ----------------
echo Installing dependencies - this may take a few minutes ...
%PY% -m pip install --user -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
if not errorlevel 1 goto check
echo Aliyun mirror failed, retrying with Tsinghua mirror ...
%PY% -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if not errorlevel 1 goto check
echo Both mirrors failed, retrying with the default PyPI index ...
%PY% -m pip install -r requirements.txt
if errorlevel 1 goto err_deps

:check
%PY% -c "import streamlit" >nul 2>nul
if errorlevel 1 goto err_deps

:run
echo.
echo Starting the web page - the browser should open in a few seconds.
echo If it does not, open http://localhost:8501 manually.
echo Keep this window open. Closing it stops the website.
echo.
%PY% -m streamlit run app.py --server.port 8501
echo.
echo The web app has stopped.
pause
goto :eof

rem ---------------- error messages ----------------
:err_app
echo [ERROR] app.py not found.
echo Put this file in the repository root, next to app.py.
pause
goto :eof

:err_python
echo [ERROR] Python 3 was not found on this computer.
echo Install it from https://www.python.org/downloads/
echo During setup tick "Add python.exe to PATH", then run this file again.
pause
goto :eof

:err_pip
echo [ERROR] pip is not available for this Python.
echo Please reinstall Python from https://www.python.org/downloads/
echo and tick "pip" in the optional features, then run this file again.
pause
goto :eof

:err_deps
echo [ERROR] Dependencies could not be installed.
echo Check the network, then run this command in the repository root:
echo    python -m pip install --user -r requirements.txt
pause
goto :eof
