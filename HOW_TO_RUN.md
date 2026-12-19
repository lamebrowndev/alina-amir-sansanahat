# Sarsarahat in ASCII: how to run it

`sarsarahat_ascii.py` paints the animation in your terminal using text characters. First it paints her layer by layer, then it plays the full 30 seconds. There is no sound.

There is no video or picture inside the file. The code draws everything. The movement was traced from the original reel.

You need the file `sarsarahat_ascii.py` and an internet connection for the first run. The steps below assume the file is in your **Downloads** folder.

## Mac

1. Open **Terminal**: press `Cmd + Space`, type `Terminal`, press Enter.
2. Install uv, a small tool that runs Python files (one time only):

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

3. Close Terminal and open it again.
4. Make the window full screen, then press `Cmd` and `-` a few times to make the text small.
5. Run it:

   ```bash
   cd ~/Downloads
   uv run sarsarahat_ascii.py
   ```

## Windows

1. Open **Windows Terminal**: press the Start key, type `Terminal`, press Enter. It comes with Windows 11. On Windows 10, get it free from the Microsoft Store. The old Command Prompt window may not show the colours properly.
2. Install uv (one time only):

   ```powershell
   winget install --id=astral-sh.uv -e
   ```

3. Close Terminal and open it again.
4. Maximise the window, then press `Ctrl` and `-` a few times to make the text small.
5. Run it in a PowerShell tab (the line starts with `PS`):

   ```powershell
   cd ~\Downloads
   $env:COLORTERM = "truecolor"
   uv run sarsarahat_ascii.py
   ```

   The `COLORTERM` line turns on full colour. Without it you get fewer colours.

## Options

Add one of these to the end of the run command, for example `uv run sarsarahat_ascii.py --mono`.

| Option | What it does |
| --- | --- |
| `--paint` | Only paints her, layer by layer |
| `--play` | Skips the painting and only plays the animation |
| `--plain` | Coloured characters with no coloured background |
| `--mono` | No colour, only characters |
| `--at 12.5` | Prints one moment (here 12.5 seconds) and stops |

Press `Ctrl + C` to stop at any time, on Mac and Windows.

## Without uv

If you already have Python 3.10 or newer, open a terminal in the folder with the file.

Mac:

```bash
python3 -m venv env
env/bin/pip install numpy pillow
env/bin/python sarsarahat_ascii.py
```

Windows:

```powershell
py -m venv env
env\Scripts\pip install numpy pillow
env\Scripts\python sarsarahat_ascii.py
```

## If something goes wrong

| Problem | Fix |
| --- | --- |
| `uv` is not found | Close the terminal completely and open it again |
| No such file | The file is in another folder. Type `cd` and a space, drag that folder into the terminal, press Enter |
| Picture is blocky | Make the text smaller and the window bigger, then run it again |
| Picture looks broken after resizing | The size is set at the start. Stop with `Ctrl + C` and run it again |
| It plays slowly or flickers | Make the text a little bigger, or add `--mono` |
| Colours look wrong on Mac | Run `export COLORTERM=truecolor` first. If it gets worse, open a new window and skip this |

Made by @sal.growth_
