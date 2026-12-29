# Moment Miner on Windows

This page takes you from an empty Windows 10 or 11 computer to clips cut out of your own videos. You type a few commands; you do not need to know programming. Moment Miner only reads your videos. It never changes, moves or deletes them, and they do not leave your computer. Only when you buy [captions](#optional-captions-for-a-small-price) or let a model find the [boring parts](#optional-shorter-versions-of-long-videos-for-a-small-price), small still pictures from them are sent to the company whose key you use, and with `search --rerank` your search and the stored speech and captions.

## What it needs

| | |
|---|---|
| Windows | 64-bit Windows 10 or 11 |
| Memory | 8 GB; indexing used 3 GB of it |
| Free disk space | about 5 GB on drive C:, and room for the clips |
| Internet | about 2.7 GB of downloads, once |
| Time to install | about 15 minutes, 5 to 10 more for the models at the first start |
| Time to prepare your videos | three to four times as long as the videos play, on a laptop without a graphics card |

You need neither Docker nor WSL. If you prefer Docker, see [With Docker instead](#with-docker-instead).

## Install, once

**1. Open PowerShell**, the Windows window for typing commands: press the Windows key, type `powershell` and press Enter. In this and every later step, paste one line at a time (right-click pastes) and press Enter.

**2. Install `uv` and FFmpeg**, the program that installs Moment Miner and the one that reads videos. `winget` is part of Windows; the first time it asks you to accept its terms.

```powershell
winget install --id astral-sh.uv -e
winget install --id Gyan.FFmpeg -e
```

Close the window and open a new one, which knows the two programs.

**3. Install Moment Miner.** The first line is long; copy all of it.

```powershell
uv tool install --python 3.12 --constraints https://raw.githubusercontent.com/valentina98/moment-miner/main/constraints.txt "moment-miner[asr,caption,siglip,smartcut] @ https://github.com/valentina98/moment-miner/archive/refs/heads/main.zip"
uv tool update-shell
```

It worked when the first line prints `Installed 1 executable: mm`. A warning after it that a folder is not on your PATH is expected; the second line corrects that. Close the window again and open a new one.

**4. Install LosslessCut**, the free program that shows the found moments in your video. Skip this step if you have it.

```powershell
cd ~
curl.exe -L -o LosslessCut.7z https://github.com/mifi/lossless-cut/releases/latest/download/LosslessCut-win-x64.7z
mkdir LosslessCut
tar.exe -xf LosslessCut.7z -C LosslessCut
```

This downloads 150 MB and takes about a minute. The program is now `LosslessCut.exe` in the folder `LosslessCut` of your user folder. If `tar.exe` reports an error, unpack `LosslessCut.7z` with [7-Zip](https://www.7-zip.org/).

## Find a moment

**5. Index the videos.** The program looks at every video in a folder once and remembers what is in it. Put your own folder between the quotes. Spaces and letters such as `ö` are fine. The folders inside it count too.

```powershell
mm index "C:\Users\Anna\My Videos"
```

To copy a folder's path, hold Shift, right-click the folder in Explorer and choose *Copy as path*; it comes with its own quotes, so do not add a second pair. For a first try, make a folder with copies of a few short videos: five minutes of video are ready in about 20 minutes.

**The first time, it asks where to keep its own files**, the index and the clips. Press Enter for a folder on drive C:, or type a folder on the drive that holds your videos. That is better when they are on another drive than C:, because LosslessCut opens a project only from the drive of its video. The folder on an external drive also works on the next computer: name it there too, and index the videos once more, which is quick, because they are recognized.

The first run also downloads the models, the files that let it recognise pictures and speech: about 2 GB, 5 to 10 minutes. You can ignore the warnings about `HF_TOKEN` and `Model config`. Then it prints an estimate and one line for each video, and ends with a line that starts with `done:`.

- **Keep the computer awake.** While it sleeps nothing is indexed. For a long run, plug it in, open *Settings > System > Power & battery* (Windows 10: *Power & sleep*), and under *Screen, sleep* choose that it never sleeps when plugged in.
- **To stop, close the window.** Later, type the same command again: it goes on, and starts again only the video it was working on.
- **For new videos**, put them into the folder and run the command again. Only the new ones are indexed.
- **For a second folder**, run the command with that one. A search looks through all folders you have indexed.
- **If people speak another language than English**, name it, for example `--speech-language de` for German at the end of the line. Otherwise the language is guessed for each video, often wrongly when the sound is short or noisy. To find what somebody said, search for the words in that language.
- **If nobody speaks in your videos**, add `--no-asr`. It then does not listen for words, which can take minutes for one short clip with wind or music.

**6. Search**, in English, for what one would see or hear.

```powershell
mm search "children on the beach"
```

After about 40 seconds it prints the moments that fit your words, the best fit first, and one `project:` line for each video:

```
C:\Users\Anna\My Videos\rome-day2.mp4
  00:01:12 - 00:01:24
project: C:\Users\Anna\.mm_data\cuts\children-on-the-beach_2026-12-26_17-35-37\rome-day2-children-on-the-beach.llc
```

It always prints its best guesses, also when nothing fits. A project is a small file that lists the moments of one video. Each search writes its projects into a new folder inside `cuts`, in the folder you named at the first start.

**7. Look at the moments in LosslessCut.** Start `LosslessCut.exe`. The first time, click *Working dir unset* at the top and choose the `cuts` folder; otherwise LosslessCut puts its own files and clips beside your videos.

Then drag the `.llc` file into the window. The video opens with the moments as segments in the list on the right. Leave the `.llc` file and the video where they are, because the project finds its video by its place.

**8. Cut the clips.** Select the path after `project:` in step 6 with the mouse, press Ctrl+C, and put it between the quotes. A path copied from Explorer brings its own quotes, so do not add a second pair.

```powershell
mm cut "C:\Users\Anna\.mm_data\cuts\children-on-the-beach_2026-12-26_17-35-37\rome-day2-children-on-the-beach.llc"
```

A clip takes about a quarter of a minute. The name of each clip is printed; the clips are in a new folder inside `cuts`. To name the folder yourself, add `-o` and a folder. If you changed a moment in LosslessCut, first choose *File > Export project (LLC)* there and save over the same `.llc` file, or the old times are cut ([more](cutting.md)).

**After you rename or move a video folder**, index it under its new name. This is quick, because the videos are recognized and not indexed again. `mm status` counts them twice until you also remove the old name, as described next for a deleted folder.

**After you delete a video folder**, searches still find its videos. Name the folder exactly as it was called before, capital letters too, and remove it from the index:

```powershell
mm prune "C:\Users\Anna\Old Videos"
```

It lists the missing videos, warns that a drive that is not plugged in looks the same, and asks. If the list is right, type `y` and press Enter. This removes no file.

The other commands are in the [README](../README.md#commands).

## When something goes wrong

### `The term 'mm' is not recognized`, or `'uv'`, or `'winget'`

The window is older than the installation: close it and open a new one. If `mm` stays unknown, type `uv tool update-shell` and open a new window once more. `winget` is missing only on an old Windows 10; [Microsoft says how to get it](https://learn.microsoft.com/windows/package-manager/winget/).

### `Microsoft Visual C++ Redistributable is not installed`, or `DLL load failed`

Windows lacks files of Microsoft that the search model needs. Install [this package from Microsoft](https://aka.ms/vs/17/release/vc_redist.x64.exe) and type the command again.

### `the folder for the index and the clips is not there`

It is on a drive that is not connected. Connect it. To use another folder, type `notepad $env:APPDATA\moment-miner\data-folder`, write that folder in place of the old one and save.

### `LosslessCut cannot open the projects`

The index and the clips are on another drive than the video. Search again with `-o` and a folder on the drive of the video, for example `-o "D:\Moments"`.

### `its video … is not there`, or `File … does not exist`

Its drive is not connected: connect it. Or the video or the project was moved after the search: search again. If you typed the path yourself, compare it with the `project:` line.

### Something else

[Report it](../README.md#report-a-problem). The page says what to write and what to leave out, because everyone can read it.

## Update

Close every window in which `mm` runs, then type this line. The index and your clips stay as they are.

```powershell
uv tool install --reinstall-package moment-miner --python 3.12 --constraints https://raw.githubusercontent.com/valentina98/moment-miner/main/constraints.txt "moment-miner[asr,caption,siglip,smartcut] @ https://github.com/valentina98/moment-miner/archive/refs/heads/main.zip"
```

`uv tool upgrade moment-miner` is not enough: it keeps the old program as long as the version number is the same.

## Remove everything

```powershell
uv tool uninstall moment-miner
uv python uninstall --all
uv cache clean
winget uninstall --id Gyan.FFmpeg
winget uninstall --id astral-sh.uv
```

Then delete in Explorer:

- the folder of the index and the clips, `C:\Users\Anna\.mm_data` if you pressed Enter at the first start. First move out the folder `cuts` if you want to keep the clips, and the file `captions.db` if you paid for captions. **If you named a folder that also holds your videos, delete in it only [the files of Moment Miner](../README.md#what-it-writes-and-where).**
- the folder `moment-miner` in `%APPDATA%`, which holds the name of that folder: type `%APPDATA%` into Explorer's address bar and press Enter, because Windows hides the place,
- the models in `C:\Users\Anna\.cache\huggingface`,
- the folder `LosslessCut` and the downloaded `LosslessCut.7z`.

## Optional: captions, for a small price

Search works without this. Captions are a few words about each 8 seconds of video, written by an AI model of the company Anthropic, so that search also finds a moment by word. They cost about $0.45 for an hour of video. For this, small still pictures from your videos are sent to Anthropic. More: [captions](captions.md).

With a key from [OpenAI](https://platform.openai.com/api-keys) instead, leave step 1 out, type `setx OPENAI_API_KEY "sk-..."` with that key in step 2, and add `--model gpt-6-luna` to the command in step 3. The pictures then go to OpenAI. What an hour of video costs there was not measured; the run still stops at the limit you type.

**1.** Make an account at the [Claude Console](https://platform.claude.com/), buy a small amount of credit and create an API key, a long password that starts with `sk-ant-`.

**2.** Store the key in Windows, with your key between the quotes. Then close the window and open a new one.

```powershell
setx ANTHROPIC_API_KEY "sk-ant-..."
```

**3.** Buy the captions for a folder you have indexed. `1` is the most this run may spend, in dollars. It says what it will buy and waits; type `y` and press Enter.

```powershell
mm caption "C:\Users\Anna\My Videos" --paid-budget-usd 1
```

For new videos, one command indexes them and buys the captions, in less time than one after the other:

```powershell
mm process "C:\Users\Anna\My Videos" --paid-budget-usd 1
```

Never send the key to anyone: whoever has it can spend your credit.

## Optional: videos that lie on their side

If a video plays lying on its side, `mm` can use it upright; the file stays as it is. The first line makes a list with a picture of each such video. A program guesses them, so look at the pictures, open `rotate.csv` with Notepad and delete the wrong lines. If it says that no video seems to lie on its side, stop there. The second line turns the videos that are left, and the third makes them ready for searching again. More: [turning](rotating.md).

```powershell
mm rotate-suggest "C:\Users\Anna\My Videos" -o "C:\Users\Anna\turn"
mm rotate "C:\Users\Anna\turn\rotate.csv"
mm index "C:\Users\Anna\My Videos"
```

## Optional: shorter versions of long videos, for a small price

The AI model can also find the long parts of a video in which nothing is going on, for less than a cent for a video of a few minutes. This needs the key from above and sends still pictures too. Your videos stay as they are; the shorter versions are new files. The first line asks for these parts, the second writes one LosslessCut project for each video that has one. Look at the projects in LosslessCut before you type the third, which cuts a clip of each part that is left. More: [shortening](shorten.md).

```powershell
mm mark "C:\Users\Anna\My Videos" --paid-budget-usd 1
mm shorten "C:\Users\Anna\My Videos" -o "C:\Users\Anna\short"
mm cut "C:\Users\Anna\short\*-short*.llc" -o "C:\Users\Anna\short"
```

## With Docker instead

This way needs more: about 15 GB on drive C:, about an hour, and one restart. Choose it if you use Docker already. Everything on this page works the same way, except where this section says something else.

**1. Install WSL and Docker Desktop.** Open PowerShell as administrator: press the Windows key, type `powershell`, right-click *Windows PowerShell* and choose *Run as administrator*. Then type this line and restart the computer. If WSL was already there, run `wsl --update` instead.

```powershell
wsl --install --no-distribution
```

Download Docker Desktop from [Docker's page for Windows](https://docs.docker.com/desktop/setup/install/windows-install/), open the file and keep *Use WSL 2 instead of Hyper-V* selected. Start *Docker Desktop* from the Start menu and accept its terms. It is ready when its window says *Engine running*, and it has to be running whenever you use Moment Miner.

**2. Download and build Moment Miner** in a normal PowerShell window:

```powershell
cd ~
curl.exe -L -o moment-miner.zip https://github.com/valentina98/moment-miner/archive/refs/heads/main.zip
tar.exe -xf moment-miner.zip
cd moment-miner-main
docker build --target runtime -t moment-miner .
```

The last line downloads about 0.8 GB and takes about 15 minutes (measured on a busy laptop). It worked when the last lines contain `naming to docker.io/library/moment-miner` and no `ERROR`.

**3. Name the folder with your videos** in every new PowerShell window, then type `.\mm.cmd` where this page says `mm`, and leave the folder out:

```powershell
cd ~\moment-miner-main
$env:VIDEOS = "C:\Users\Anna\My Videos"
.\mm.cmd index
.\mm.cmd search "children on the beach"
```

- **For a second folder**, set `$env:VIDEOS` to it and index it. A search looks through all folders you have indexed. To cut a moment, set `$env:VIDEOS` to the folder of its video first.
- **Clips and projects** can only be written into the folder you picked at the first start, so a folder after `-o` has to be inside it. For videos on another drive, name a folder there before you search and cut: `$env:OUT = "D:\Moments"`.
- **A key** goes into the file `.env` instead of `setx`: type `copy .env.example .env`, then `notepad .env`, paste the key directly after `ANTHROPIC_API_KEY=`, save and close.
- **After you delete or rename a video folder**, set `$env:VIDEOS` to its old name and type `.\mm.cmd prune`.
- **Several projects at once**, as for shorter versions: `mm.cmd` does not know `*`, so cut them one by one.
- **`mm serve`** does not work through `mm.cmd`.

### `failed to connect to the docker API`

Docker Desktop is not running. Start it and wait for *Engine running*.

### `Name the folder with your videos first`

This PowerShell window does not know your folder yet, or the folder does not exist. Do step 3 again. A network folder, whose path starts with `\\`, does not work: copy the videos to this computer first.

### `'roll' is not recognized as an internal or external command`

Windows cuts a text in two when it has an `&` and no space, such as `rock&roll`. Put single quotes around the double ones, for a path too:

```powershell
.\mm.cmd search '"rock&roll"'
```

### `Read-only file system`

The folder after `-o`, or the file after `--labels`, is outside the folder you picked at the first start. Name one inside it, or set `$env:OUT` as in step 3.

### `The term '.\mm.cmd' is not recognized`

PowerShell is in another folder. Type `cd ~\moment-miner-main`.

### Docker Desktop says that virtualization is not enabled

It is switched off in the computer's own settings, the BIOS. [Docker explains how to turn it on](https://docs.docker.com/desktop/troubleshoot-and-support/troubleshoot/topics/#virtualization-must-be-turned-on).

### Remove the Docker version

```powershell
docker volume rm moment-miner-models
docker image rm moment-miner
```

Then delete the folder `moment-miner-main`, the file `moment-miner.zip` the folder `moment-miner` in `%APPDATA%` and the folder of the index and the clips in Explorer, with the same care as in [Remove everything](#remove-everything). Docker keeps the disk space it once took. If you use Docker for nothing else, uninstall *Docker Desktop* in Windows' *Settings > Apps*: [that deletes all its data](https://docs.docker.com/desktop/uninstall/) and gives the space back.
