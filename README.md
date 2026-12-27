# gnm-character-creation-kit

Turns a few matching images of one face into a photorealistic, relightable Blender head, using Google's GNM for the shape.

> **Status: works on one face.** It rebuilds the example character (`reference/target_result.jpg`) from start to finish. A second character has not been tried. `CLAUDE.md` says what is left.

## Start

Open this folder in Claude Code and say: *"Read CLAUDE.md and take over from there."*

## Install

Needs Python 3.13 (for Blender's `bpy` 5.3 package). Developed on Linux; Windows and Mac are untested.

```
python3.13 -m venv .venv && source .venv/bin/activate
git clone https://github.com/google/GNM ../GNM
git -C ../GNM checkout 69a73d4e70c0daacdb2af9e71cc8e52260868781
pip install -e "../GNM[predict,mitsuba]"
pip install -r requirements.txt
python kit.py setup
```

The GNM model files download from Hugging Face on first use. They are not in this repo.

## Use

```
python kit.py run example --to shape    # then look at characters/example/out/check_2_shape.jpg
python kit.py run example               # skin, hair and final renders
```

To run the slow parts on another Linux computer over SSH, create `.remote.json` as described in `tools/remote.py`, run `python kit.py remote setup` once, then add `--remote` to `run`.

To make images for a new character, put your Gemini key in `~/.config/gemini/key` or set `GEMINI_API_KEY` (never in a file here), then use `kit.py new` and `kit.py generate`. `python kit.py -h` lists every command.
