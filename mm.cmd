@echo off
rem Runs one mm command in Docker on Windows, which has no make: docs/windows.md.
rem A .cmd, because Windows does not run a .ps1 script unless its settings are changed.
setlocal
if not defined VIDEOS goto :novideos
if not exist "%VIDEOS%\" goto :novideos
for %%I in ("%VIDEOS%") do set "SRC=%%~fI"
rem Beside the videos, because a project finds its video only on its own drive.
for %%I in ("%VIDEOS%\..\Moments") do set "OUT=%%~fI"

rem Every folder has a place of its own in the container, so that the index keeps
rem several. All drives are named, because a search also finds videos of a folder
rem that is not open now.
set "DRIVE="
set "HOSTS="
for %%D in (A B C D E F G H I J K L M N O P Q R S T U V W X Y Z) do (
  if /i "%SRC:~0,2%"=="%%D:" set "DRIVE=%%D"
  call set "HOSTS=%%HOSTS%%/videos/%%D=%%D:/;"
)
if not defined DRIVE goto :novideos
rem The letter as in the list above: typed as c: it would look like another drive.
set "SRC=%DRIVE%%SRC:~1%"
set "OUT=%DRIVE%%OUT:~1%"
set "INSIDE=/videos/%DRIVE%%SRC:~2%"
set "INSIDE=%INSIDE:\=/%"

if not exist "%OUT%\" mkdir "%OUT%" 2>nul
if not exist "%OUT%\" goto :nomoments

rem These work on a folder: the open one, or prune would offer to remove all others.
set "FOLDER="
for %%C in (index caption mark shorten annotate prune) do if "%~1"=="%%C" set FOLDER="%INSIDE%"
set "KEYS="
if exist "%~dp0.env" set KEYS=--env-file "%~dp0.env"
docker run --rm --init -i %KEYS% ^
  -e "MM_HOST_PATHS=%HOSTS%/data/cuts=%OUT:\=/%" ^
  -v "%SRC%:%INSIDE%:ro" ^
  -v "%OUT%:/data/cuts" ^
  -v moment-miner-data:/data ^
  -v moment-miner-models:/root/.cache ^
  moment-miner %* %FOLDER%
set "RESULT=%errorlevel%"
if "%~1"=="cut" if not "%RESULT%"=="0" (
  echo mm.cmd opens one video folder at a time, now "%SRC%".
  echo To cut a video of another folder, set $env:VIDEOS to that folder and search again.
)
exit /b %RESULT%

:novideos
echo Name the folder with your videos first, for example:
echo   $env:VIDEOS = "C:\Users\Anna\Videos"
exit /b 1

:nomoments
echo Cannot make the folder "%OUT%", where the moments you find are saved.
echo Copy the videos into a folder of your own, for example in C:\Users\Anna, and name that one.
exit /b 1
