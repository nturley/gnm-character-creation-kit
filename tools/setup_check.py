"""Build the small native rasteriser and report what works on this computer."""
import importlib, os, platform, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PIPE = os.path.join(ROOT, "pipeline"); OUT = os.path.join(PIPE, "_native"); bad = 0
os.makedirs(OUT, exist_ok=True); src, so = os.path.join(PIPE, "raster.c"), os.path.join(OUT, "ras.so")


def say(ok, text):
    global bad; bad += not ok; print(("ok    " if ok else "FIX   ") + text)


say(sys.version_info[:2] == (3, 13), f"Python {platform.python_version()} (Blender's bpy 5.3 package needs 3.13)")
for m, pip in (("numpy", "numpy"), ("cv2", "opencv-contrib-python"), ("scipy", "scipy"), ("PIL", "pillow"), ("jax", "jax"), ("bpy", "bpy"), ("gnm", "see README: install GNM"), ("ai_edge_litert", "ai-edge-litert")):
    try: importlib.import_module(m); say(True, m)
    except Exception as e: say(False, f"{m}: {type(e).__name__} - install {pip}")
flags = ["-O3", "-ffast-math", "-shared", src, "-o", so] + ([] if os.name == "nt" else ["-fPIC", "-lm"]); built = False
for cc in ([c] for c in ("gcc", "clang", "cc") if shutil.which(c)):
    built = subprocess.call(cc + flags) == 0
    if built: break
if not built:
    try: import ziglang; built = subprocess.call([sys.executable, "-m", "ziglang", "cc"] + flags) == 0
    except ImportError: pass
say(built and os.path.exists(so), "native rasteriser" + ("" if built else ": no C compiler found - pip install ziglang, then run setup again"))
try:
    import bpy; sys.path.insert(0, PIPE); from render_device import use_gpu
    kind = use_gpu(bpy.context.scene, quiet=True); print("note  Blender", bpy.app.version_string, "will render on", kind, "" if kind != "CPU" else "(slow: about 4-5 minutes per finished view on two cores)")
except Exception as e: say(False, f"Blender device check: {e}")
import gemini_key; print("note  Gemini key", "found" if gemini_key.find() else "not found (only needed for: kit.py generate)")
sys.exit("Fix the items above, then run setup again." if bad else 0)
