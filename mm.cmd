@echo off
rem Runs one mm command in Docker on Windows, which has no make: docs/windows.md.
rem A .cmd, because Windows does not run a .ps1 script unless its settings are changed.
setlocal
if not defined VIDEOS goto :novideos
if not exist "%VIDEOS%\" goto :novideos
for %%I in ("%VIDEOS%") do set "SRC=%%~fI"
rem On the drive of the videos, because a project names its video by a relative path.
for %%I in ("%VIDEOS%\..\Moments") do set "OUT=%%~fI"
set "KEYS="
if exist "%~dp0.env" set KEYS=--env-file "%~dp0.env"
docker run --rm --init -i %KEYS% ^
  -e "MM_HOST_PATHS=/videos=%SRC:\=/%;/data/cuts=%OUT:\=/%" ^
  -v "%SRC%:/videos:ro" ^
  -v "%OUT%:/data/cuts" ^
  -v moment-miner-data:/data ^
  -v moment-miner-models:/root/.cache ^
  moment-miner %*
exit /b %errorlevel%

:novideos
echo Name the folder with your videos first, for example:
echo   $env:VIDEOS = "C:\Users\Anna\Videos"
exit /b 1
