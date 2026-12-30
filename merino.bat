@echo off
:: SPDX-License-Identifier: AGPL-3.0-or-later
:: Copyright (C) 2026 Merino Contributors
:: See the LICENSE file for the full AGPL-3.0 text.
rem merino for Windows: run from this folder, or add the folder to PATH.
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 "%~dp0merino.py" %*
  exit /b %errorlevel%
)
where python >nul 2>nul
if %errorlevel%==0 (
  python "%~dp0merino.py" %*
  exit /b %errorlevel%
)
echo merino: Python 3.10+ not found. Install Python, or set PYTHON.
exit /b 1
