@echo off
setlocal
cd /d "%~dp0.."
set "DEMO_PYTHON=%NLP_DEMO_PYTHON%"
if not defined DEMO_PYTHON if exist ".venv_reuters\Scripts\python.exe" set "DEMO_PYTHON=.venv_reuters\Scripts\python.exe"
if not defined DEMO_PYTHON (
  echo The documented Python environment is missing. See README.md.
  pause
  exit /b 1
)
"%DEMO_PYTHON%" -B demo\run_demo.py --saved --example difficult --compare
if errorlevel 1 (
  echo Demonstration failed. See deliverables\corrected\demonstration_guide.md.
  pause
)
