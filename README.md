# gnm-character-creation-kit

Turns a few matching images of one face into a photorealistic, relightable Blender head, using Google's GNM for the shape.

> **Status: unfinished.** The method works: it produced `reference/target_result.jpg`. The scripts here are a reorganised copy of the ones that made it, and the reorganised version has not been run past its first step. `CLAUDE.md` says what is left.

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

To make images for a new character, set `GEMINI_API_KEY` in your environment (never in a file here), then use `kit.py new` and `kit.py generate`. `python kit.py -h` lists every command.
