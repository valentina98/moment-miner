# Moment Miner on Windows

This page takes you from an empty Windows 10 or 11 computer to clips cut out of your own videos. You type a few commands; you do not need to know programming. Moment Miner only reads your videos. It never changes, moves or deletes them, and they do not leave your computer. Only when you buy [captions](#optional-captions-for-a-small-price) or let a model find the [boring parts](#optional-shorter-versions-of-long-videos-for-a-small-price), small still pictures from them are sent to the company whose key you use, and with `search --rerank` your search and the stored speech and captions.

## What it needs

| | |
|---|---|
| Windows | 64-bit Windows 10 (version 22H2) or Windows 11 (version 23H2 or newer) |
| Memory | 8 GB, which Docker Desktop asks for; indexing used 1.6 GB of it |
| Free disk space | about 15 GB on drive C:, and room for the clips |
| Internet | about 4 GB of downloads, once |
| Time to install | about an hour with one restart, mostly waiting (estimate) |
| Time to prepare your videos | 1.3 to 2.5 times their length on a laptop without a special graphics card. When people speak in them, add about 1.2 times their length. One hour of video needs one and a half to four hours |

## Install, once

**1. Open PowerShell as administrator.** PowerShell is the Windows window for typing commands. Press the Windows key, type `powershell`, right-click *Windows PowerShell* and choose *Run as administrator*. In this and every later step, paste one line at a time (right-click pastes) and press Enter.

**2. Install WSL**, the part of Windows that runs Linux programs. [Microsoft's instructions](https://learn.microsoft.com/windows/wsl/install) have more.

```powershell
wsl --install --no-distribution
```

Restart the computer when it is done. If WSL was already there, run `wsl --update` instead.

**3. Install Docker Desktop**, the free program that Moment Miner runs in. Download it from [Docker's page for Windows](https://docs.docker.com/desktop/setup/install/windows-install/), open the downloaded file and keep *Use WSL 2 instead of Hyper-V* selected. Then start *Docker Desktop* from the Start menu and accept its terms. It is ready when its window says *Engine running*. It has to be running whenever you use Moment Miner.

**4. Open a normal PowerShell window**: Windows key, type `powershell`, Enter. Close the administrator one if it is still open.

**5. Install LosslessCut**, the free program that shows the found moments in your video. Skip this step if you have it.

```powershell
cd ~
curl.exe -L -o LosslessCut.7z https://github.com/mifi/lossless-cut/releases/latest/download/LosslessCut-win-x64.7z
mkdir LosslessCut
tar.exe -xf LosslessCut.7z -C LosslessCut
```

This downloads 150 MB and takes about a minute. The program is now `LosslessCut.exe` in the folder `LosslessCut` of your user folder. If `tar.exe` reports an error, unpack `LosslessCut.7z` with [7-Zip](https://www.7-zip.org/).

**6. Download and build Moment Miner.**

```powershell
cd ~
curl.exe -L -o moment-miner.zip https://github.com/valentina98/moment-miner/archive/refs/heads/main.zip
tar.exe -xf moment-miner.zip
cd moment-miner-main
docker build --target runtime -t moment-miner .
```

The last line downloads about 0.8 GB and takes about 15 minutes (measured on a busy laptop). It worked when the last lines contain `naming to docker.io/library/moment-miner` and no `ERROR`.

## Find a moment

**7. Say where your videos are.** Put your own folder between the quotes. Spaces and letters such as `ö` are fine. The folders inside it count too.

```powershell
$env:VIDEOS = "C:\Users\Anna\My Videos"
```

Nothing is printed. To copy a folder's path, hold Shift, right-click the folder in Explorer and choose *Copy as path*; it comes with its own quotes. For a first try, make a folder with copies of a few short videos: five minutes of video are ready in 7 to 20 minutes.

**8. Index the videos.** The program looks at every video in the folder once and remembers what is in it.

```powershell
.\mm.cmd index
```

The first run also downloads the models, the files that let it recognise pictures and speech: about 2 GB, 5 to 10 minutes. You can ignore the warnings about `HF_TOKEN` and `Model config`. Then it prints an estimate and one line for each video, and ends with a line that starts with `done:`.

- **Keep the computer awake.** While it sleeps nothing is indexed. For a long run, plug it in, open *Settings > System > Power & battery*, and under *Screen, sleep* choose that it never sleeps when plugged in.
- **To stop, close the window.** Later, start again as under [The next time](#the-next-time) and repeat this step: it goes on, and starts again only the video it was working on.
- **For new videos**, put them into the folder and run the command again. Only the new ones are indexed.
- **If people speak another language than English**, name it, for example `.\mm.cmd index --speech-language de` for German. Otherwise the language is guessed for each video, often wrongly when the sound is short or noisy. To find what somebody said, search for the words in that language.
- **If nobody speaks in your videos**, type `.\mm.cmd index --no-asr`. It then does not listen for words, which can take minutes for one short clip with wind or music.

**9. Search**, in English, for what one would see or hear.

```powershell
.\mm.cmd search "children on the beach"
```

After 20 seconds, or up to one and a half minutes on a busy computer, it prints the best moments, the best first, and one `project:` line for each video:

```
C:/Users/Anna/My Videos/beach.mp4
  00:01:12 - 00:01:22  (score 0.0312)
project: C:/Users/Anna/Moments/children-on-the-beach_2026-07-01_10-15-00/beach-children-on-the-beach.llc
```

It always prints its best guesses, also when nothing fits. A project is a small file that lists the moments of one video. Projects are in a new folder, `Moments`, beside your video folder: `C:\Users\Anna\Moments` for `C:\Users\Anna\My Videos`, and `D:\Moments` for `D:\Holiday` or the whole drive `D:\`. If Windows does not let you write there, `mm.cmd` stops and [says so](#cannot-make-the-folder-moments).

**10. Look at the moments in LosslessCut.** Start `LosslessCut.exe`. The first time, click *Working dir unset* at the top and choose the `Moments` folder; otherwise LosslessCut puts its own files and clips beside your videos.

Then drag the `.llc` file from the `Moments` folder into the window. The video opens with the moments as segments in the list on the right. Leave the `.llc` file and the video where they are, because the project finds its video by its place.

**11. Cut the clips.** Copy the path from a `project:` line of step 9 and put it between the quotes. A path copied from Explorer works too; it brings its own quotes, so do not add a second pair. For a path with an `&` but no space, see [below](#roll-is-not-recognized-as-an-internal-or-external-command).

```powershell
.\mm.cmd cut "C:/Users/Anna/Moments/children-on-the-beach_2026-07-01_10-15-00/beach-children-on-the-beach.llc"
```

A clip of ten seconds takes about half a minute. The name of each clip is printed; the clips are in a new folder inside `Moments`. To name that folder yourself, add `-o` with a folder inside `Moments`, such as `-o "C:/Users/Anna/Moments/best"`; `mm.cmd` can write nowhere else. If you changed a moment in LosslessCut, first choose *File > Export project (LLC)* there and save over the same `.llc` file, or the old times are cut ([more](cutting.md)).

## The next time

Start Docker Desktop, open PowerShell and type:

```powershell
cd ~\moment-miner-main
$env:VIDEOS = "C:\Users\Anna\My Videos"
.\mm.cmd search "birthday cake"
```

**For a second folder**, name it and index it. The first one stays in the index:

```powershell
$env:VIDEOS = "D:\Holiday 2026"
.\mm.cmd index
```

A search looks through all folders you have indexed, whichever one is set. To cut a moment, or to open one from another drive in LosslessCut, set `$env:VIDEOS` to the folder of that video and search again, because each folder has its own `Moments` beside it.

**After you rename or move a video folder**, index it under its new name. This is quick, because the videos are recognized and not indexed again. `mm status` counts them twice until you also remove the old name, as described next for a deleted folder.

**After you delete a video folder**, searches still find its videos. Name the folder exactly as it was called before, capital letters too, and remove it from the index:

```powershell
$env:VIDEOS = "C:\Users\Anna\Old Videos"
.\mm.cmd prune
```

It lists the missing videos, warns that a drive that is not plugged in looks the same, and asks. If the list is right, type `y` and press Enter. This removes no file.

The other commands are in the [README](../README.md#commands). Write `.\mm.cmd` where it says `mm`, and leave out `FOLDER`: it is always the one in `$env:VIDEOS`. `mm serve` does not work through `mm.cmd`.

## When something goes wrong

### `failed to connect to the docker API`

Docker Desktop is not running. Start it and wait for *Engine running*.

### `Name the folder with your videos first`

This PowerShell window does not know your folder yet, or the folder does not exist. Do step 7 again. A network folder, whose path starts with `\\`, does not work: copy the videos to this computer first.

### `Cannot make the folder …\Moments`

The place beside your video folder cannot be written, for example on a read-only drive. Copy the videos into a folder of your own, such as `C:\Users\Anna\My Videos`, and do step 7 with that one.

### `its video … is not there`, or `File … does not exist`

The video or its project belongs to another folder than the one in `$env:VIDEOS`. Set `$env:VIDEOS` to that folder and search again. If you typed the path yourself, compare it with the `project:` line: capital letters count. If the folder is right and the message says that the project `holds only the video's name`, another folder of yours holds a video of the same name: in LosslessCut, export the project into the folder of its video.

### `'roll' is not recognized as an internal or external command`

Windows cuts a text in two when it has an `&` and no space, such as `rock&roll`. Put single quotes around the double ones, for a path too:

```powershell
.\mm.cmd search '"rock&roll"'
```

### `Read-only file system`

The folder after `-o`, or the file after `--labels`, is outside `Moments`. Name one inside it.

### `The term '.\mm.cmd' is not recognized`

PowerShell is in another folder. Type `cd ~\moment-miner-main`.

### Docker Desktop says that virtualization is not enabled

It is switched off in the computer's own settings, the BIOS. [Docker explains how to turn it on](https://docs.docker.com/desktop/troubleshoot-and-support/troubleshoot/topics/#virtualization-must-be-turned-on).

### LosslessCut does not find the video

The project or the video was moved after the search, or they are on two drives. Set `$env:VIDEOS` to the folder of the video and search again.

### Something else

[Report it](../README.md#report-a-problem). The page says what to write and what to leave out, because everyone can read it.

## Remove everything

Delete the index, the models and the program:

```powershell
docker volume rm moment-miner-data moment-miner-models
docker image rm moment-miner
```

Then delete the folders `moment-miner-main`, `LosslessCut` and every `Moments` in Explorer, and the two downloaded files `moment-miner.zip` and `LosslessCut.7z`. Keep `Moments` if you want the clips.

Docker keeps the disk space it once took. If you use Docker for nothing else, uninstall *Docker Desktop* in Windows' *Settings > Apps*: [that deletes all its data](https://docs.docker.com/desktop/uninstall/) and gives the space back. Your videos are not touched.

## Optional: captions, for a small price

Search works without this. Captions are a few words about each 8 seconds of video, written by an AI model of the company Anthropic, so that search also finds a moment by word. They cost about $0.45 for an hour of video. For this, small still pictures from your videos are sent to Anthropic. More: [captions](captions.md).

With a key from [OpenAI](https://platform.openai.com/api-keys) instead, leave step 1 out, write `OPENAI_API_KEY=` and the key on a line of its own in step 2, and add `--model gpt-6-luna` to the command in step 3. The pictures then go to OpenAI. What an hour of video costs there was not measured; the run still stops at the limit you type.

**1.** Make an account at the [Claude Console](https://platform.claude.com/), buy a small amount of credit and create an API key, a long password that starts with `sk-ant-`.

**2.** Store the key in the file `.env`. Paste it directly after `ANTHROPIC_API_KEY=`, save and close.

```powershell
copy .env.example .env
notepad .env
```

**3.** Buy the captions for the folder in `$env:VIDEOS`, after step 8. `1` is the most this run may spend, in dollars. It says what it will buy and waits; type `y` and press Enter.

```powershell
.\mm.cmd caption --allow-paid --paid-budget-usd 1
```

For new videos, one command does step 8 and this step together, in less time than one after the other. Without the two options it does step 8 only:

```powershell
.\mm.cmd process --allow-paid --paid-budget-usd 1
```

Never send the file `.env` to anyone: whoever has the key can spend your credit.

## Optional: videos that lie on their side

If a video plays lying on its side, `mm` can use it upright; the file stays as it is. The first line makes a list with a picture of each such video. A program guesses them, so look at the pictures and delete the wrong lines of `rotate.csv`. The second line turns the videos that are left, and the third makes them ready for searching again. More: [turning](rotating.md).

```powershell
.\mm.cmd rotate-suggest -o "C:/Users/Anna/Moments/turn"
.\mm.cmd rotate "C:/Users/Anna/Moments/turn/rotate.csv"
.\mm.cmd index
```

## Optional: shorter versions of long videos, for a small price

The AI model can also find the long parts of a video in which nothing is going on, for less than a cent for a video of a few minutes. This needs the key from above and sends still pictures too. Your videos stay as they are; the shorter versions are new files. More: [shortening](shorten.md), whose own commands are for Linux and macOS.

**1.** Ask for these parts, and write one LosslessCut project for each video that has one, without them. Use a folder inside `Moments`:

```powershell
.\mm.cmd mark --allow-paid --paid-budget-usd 1
.\mm.cmd shorten -o "C:/Users/Anna/Moments/short"
```

With a key from OpenAI, add `--model gpt-6-luna` to the first line.

If the model finds nothing worth keeping in a whole video, the second line also writes a list of such videos, `free-space_<time>.txt`, into the same folder. The list is no permission to delete: watch a video to its end first, because a model picked it and can be wrong.

**2.** Open the projects in LosslessCut, as in step 10, and correct the parts if you like. Then save with *File > Export project (LLC)* over the same file.

**3.** Make a clip of each part that is left, or with `--join` after `cut` one video of all parts. Run the second line only if you want to free space: it writes a new list, which also names the originals that now have a shorter version. It deletes nothing, and what is said above about the list holds for these too.

```powershell
Get-ChildItem "C:/Users/Anna/Moments/short/*" -Include *-short*.llc | ForEach-Object { .\mm.cmd cut $_.FullName -o "C:/Users/Anna/Moments/short" }
.\mm.cmd shorten -o "C:/Users/Anna/Moments/short"
```

If a video has only one good part, name that video, and check and cut the project as above:

```powershell
.\mm.cmd best "C:/Users/Anna/My Videos/beach.mp4" -o "C:/Users/Anna/Moments/best"
```
