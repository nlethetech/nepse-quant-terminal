@echo off
rem Double-click to start. It looks for Python and installs nothing.
cd /d "%~dp0"
if not exist "%~dp0nepse_helper\__main__.py" goto extract
rem The newer "py" would fetch Python by itself. The helper never installs anything, so that is switched off.
set PYTHON_MANAGER_AUTOMATIC_INSTALL=false
for %%P in ("py -3" "python") do (
    %%~P -c "import sys, tkinter; sys.exit(sys.version_info < (3, 9) or tkinter.TkVersion < 8.6)" >nul 2>nul && (
        %%~P -B -c "import os, subprocess, sys; w = os.path.join(os.path.dirname(sys.executable), 'pythonw.exe'); subprocess.Popen([w if os.path.exists(w) else sys.executable, '-B', '-m', 'nepse_helper'])"
        exit /b 0
    )
)
echo The helper needs Python, and this computer does not have it yet, or it is too old.
echo.
echo 1. Open https://www.python.org/downloads/ in your browser.
echo 2. Download Python for Windows and open the file. Leave the choices as they are.
echo 3. Then double-click "Start the helper.bat" again.
echo.
pause
exit /b 1

:extract
echo The helper's other files are not beside this file. Probably it is still inside the zip file.
echo.
echo 1. Close this window and go back to the zip file you downloaded.
echo 2. Right-click the zip file and choose "Extract All". Extract first, then open the new folder.
echo 3. Double-click "Start the helper.bat" there.
echo.
pause
exit /b 1
