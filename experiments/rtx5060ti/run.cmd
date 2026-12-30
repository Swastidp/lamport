@echo off
rem The one command for the Windows PC. Everything goes into the "work" folder next to this file.
rem No labels or goto here on purpose: the repository checks files out with LF line endings.
setlocal
cd /d "%~dp0"
set "UV_CACHE_DIR=%~dp0work\uv-cache"
set "UV_NO_CONFIG=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PY=%~dp0work\python\python.exe"
set "PY_URL=https://github.com/astral-sh/python-build-standalone/releases/download/20250529/cpython-3.12.10%%2B20250529-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
set "PY_SHA=ca22a9a9e64ecab6d0b5de7cdf8b679ccaa41e9def6aaa2b4aaa6bb23ec7aaba"

rem Checked before any download; kit.py repeats it by actually loading the DLLs.
where uv >nul 2>nul || (echo uv is not on PATH. & exit /b 1)
for %%D in (msvcp140 vcruntime140 vcruntime140_1) do if not exist "%SystemRoot%\System32\%%D.dll" (
  echo %%D.dll is missing. Install the Microsoft Visual C++ Redistributable x64, then run this again.
  exit /b 1
)

if not exist "%PY%" (
  echo This kit uses its own Python 3.12.10, kept inside the work folder.
  echo   URL     "%PY_URL%"
  echo   size    21172386 bytes
  echo   SHA-256 %PY_SHA%
  choice /c YN /m "Download it"
  if errorlevel 2 exit /b 1
  if not exist work mkdir work
  curl.exe -L --fail -o work\python.tar.gz "%PY_URL%" || exit /b 1
  certutil -hashfile work\python.tar.gz SHA256 | findstr /i /x %PY_SHA% >nul || (echo SHA-256 mismatch for Python & exit /b 1)
  tar -xzf work\python.tar.gz -C work || exit /b 1
)

"%PY%" -B kit.py %*
