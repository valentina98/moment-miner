@echo off
rem Runs one mm command in Docker on Windows, which has no make: docs/windows.md.
rem A .cmd, because Windows does not run a .ps1 script unless its settings are changed.
setlocal
if not defined VIDEOS goto :novideos
if not "%~1"=="prune" if not exist "%VIDEOS%\" goto :novideos
for %%I in ("%VIDEOS%") do set "SRC=%%~fI"

rem The folder of the index and the clips. Picked at the first start by the rules of
rem moment_miner/home.py, because mm without Docker reads the same file, in UTF-8.
set "PICK=%APPDATA%\moment-miner\data-folder"
set "OWN=%USERPROFILE%\.mm_data"
set "DATA="
for /f "tokens=2 delims=:." %%P in ('chcp') do set "PAGE=%%P"
chcp 65001 >nul
if exist "%PICK%" set /p DATA=<"%PICK%"
chcp %PAGE% >nul
if defined DATA set "DATA=%DATA:"=%"
if defined DATA if not exist "%DATA%\" goto :nodata
if not defined DATA if exist "%OWN%\" set "DATA=%OWN%"
if defined DATA goto :picked
echo Moment Miner keeps its index, the captions and the clips it cuts in one folder.
echo Best is one on the drive that holds your videos: it works on another computer too,
echo and on Windows LosslessCut opens a project only from the drive of its video.
:ask
set "DATA="
set /p "DATA=Folder [%OWN%]: "
if defined DATA set "DATA=%DATA:"=%"
if not defined DATA set "DATA=%OWN%"
for %%I in ("%DATA%") do set "DATA=%%~fI"
if "%DATA:~3%"=="" set "DATA=%DATA%moment-miner"
if not exist "%DATA%\" mkdir "%DATA%" 2>nul
2>nul (type nul >"%DATA%\.moment-miner-try")
if not exist "%DATA%\.moment-miner-try" echo Cannot write to "%DATA%".& if /i "%DATA%"=="%OWN%" (exit /b 1) else goto :ask
del "%DATA%\.moment-miner-try"
if not exist "%PICK%\..\" mkdir "%PICK%\.."
chcp 65001 >nul
>"%PICK%" echo %DATA:&=^&%
chcp %PAGE% >nul
echo The folder is "%DATA%". To change it, edit "%PICK%".
echo.
:picked

rem Every folder has a place of its own in the container, so that the index keeps
rem several. All drives are named, because a search also finds videos of a folder
rem that is not open now.
set "DRIVE="
set "HOSTS="
for %%D in (A B C D E F G H I J K L M N O P Q R S T U V W X Y Z) do (
  if /i "%SRC:~0,2%"=="%%D:" set "DRIVE=%%D"
  if /i "%DATA:~0,2%"=="%%D:" set "DATA=%%D%DATA:~1%"
  call set "HOSTS=%%HOSTS%%/videos/%%D=%%D:/;"
)
if not defined DRIVE goto :novideos
rem The letter as in the list above: typed as c: it would look like another drive.
set "SRC=%DRIVE%%SRC:~1%"
set "INSIDE=/videos/%DRIVE%%SRC:~2%"
set "INSIDE=%INSIDE:\=/%"

rem Only prune takes a folder that is gone; Docker would make it again.
set "OPEN="
if exist "%SRC%\" set OPEN=-v "%SRC%:%INSIDE%:ro"

rem Another folder for projects and clips, as with make: LosslessCut opens a project
rem only from the drive of its video, and the folder above is on one drive.
set "TO="
if not defined OUT goto :noout
for %%I in ("%OUT%") do set "OUT=%%~fI"
if not exist "%OUT%\" mkdir "%OUT%" 2>nul
if not exist "%OUT%\" echo Cannot make the folder "%OUT%" of $env:OUT.& exit /b 1
for %%D in (A B C D E F G H I J K L M N O P Q R S T U V W X Y Z) do if /i "%OUT:~0,2%"=="%%D:" set "OUT=%%D%OUT:~1%"
set OPEN=%OPEN% -v "%OUT%:/out"
set "HOSTS=/out=%OUT:\=/%;%HOSTS%"
for %%C in (search cut shorten best overview rotate-suggest) do if "%~1"=="%%C" set "TO=-o /out"
:noout

rem These work on a folder: the open one, or prune would offer to remove all others.
set "FOLDER="
for %%C in (index caption process mark shorten overview rotate-suggest annotate prune) do if "%~1"=="%%C" set FOLDER="%INSIDE%"
rem Only these can use a key.
set "KEYS="
for %%C in (search caption process mark probe models) do if "%~1"=="%%C" if exist "%~dp0.env" set KEYS=--env-file "%~dp0.env"
rem Without this, Docker adds advice of its own below every error.
set "DOCKER_CLI_HINTS=false"
rem --read-only: a file written outside the folders below would be lost without a word.
docker run --rm --init -i --read-only --tmpfs /tmp %KEYS% ^
  -e "MM_HOST_PATHS=%HOSTS%/data=%DATA:\=/%" ^
  %OPEN% ^
  -v "%DATA%:/data" ^
  -v moment-miner-models:/root/.cache ^
  moment-miner %* %TO% %FOLDER%
set "RESULT=%errorlevel%"
if "%~1"=="cut" if not "%RESULT%"=="0" (
  echo If the project or its video belongs to another folder than "%SRC%",
  echo set $env:VIDEOS to that folder. Clips can only be written in "%DATA%" or $env:OUT.
)
exit /b %RESULT%

:novideos
echo Name the folder with your videos first, one on a drive with a letter, for example:
echo   $env:VIDEOS = "C:\Users\Anna\Videos"
exit /b 1

:nodata
echo The folder for the index and the clips is not there: "%DATA%".
echo Connect its drive, or write another folder into "%PICK%".
exit /b 1
