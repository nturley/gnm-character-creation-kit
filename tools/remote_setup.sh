# Sent by "kit.py remote setup" and run in the project folder on the remote Linux computer. Needs no root.
# Everything it installs (uv, Python, GNM, caches, models) goes in .remote-env/ and .venv/.
set -euo pipefail
B="$PWD/.remote-env"; mkdir -p "$B"
export UV_CACHE_DIR="$B/uv-cache" UV_PYTHON_INSTALL_DIR="$B/python"
[ -x "$B/bin/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$B/bin" sh
[ -d "$B/GNM/.git" ] || { git init -q "$B/GNM"; git -C "$B/GNM" remote add origin https://github.com/google/GNM; }
git -C "$B/GNM" fetch -q --depth 1 origin 69a73d4e70c0daacdb2af9e71cc8e52260868781
git -C "$B/GNM" checkout -q FETCH_HEAD
"$B/bin/uv" venv -q --clear --python 3.13 .venv
# GNM asks for these but this pipeline doesn't use them (opencv-python also clashes with opencv-contrib-python)
for p in tensorflow notebook ipywidgets opencv-python; do echo "$p; sys_platform == 'never'"; done > "$B/override.txt"
"$B/bin/uv" pip install -q --python .venv/bin/python --override "$B/override.txt" -e "$B/GNM[predict,mitsuba]" -r requirements.txt
KIT_DEVICE=CPU .venv/bin/python kit.py setup
