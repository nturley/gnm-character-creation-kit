#!/usr/bin/env python3
"""Turn a few matching images of one face into a finished Blender character.

  kit.py setup                          build the native helper and check this computer
  kit.py new NAME                       start a character folder
  kit.py generate NAME --describe ".."  make the source images with Gemini (costs money); --hair bun|short|bald
  kit.py check NAME                     do the front and side images agree?
  kit.py run NAME [--to shape]          run the pipeline, resuming where it stopped
  kit.py run NAME --from hair           redo from a stage onwards
  kit.py eyegrid NAME                   enlarged eyes with a grid, for tracing the lids
  kit.py preview NAME [--view side]     quick render without SSS
  kit.py measure NAME                   compare the last render's colour and texture with the images
  kit.py lenstest NAME 1.6 3.0          try other lens settings for the fit (about 6 minutes each)
  kit.py likeness NAME                  are the facial features where they are in the images?

Add --remote to run, preview, check, eyegrid, measure, likeness or lenstest to do the work on another computer (see tools/remote.py):
  kit.py remote setup                   install everything there
  kit.py remote status                  what is running there
  kit.py remote fetch NAME [--all]      get the results so far (--all: the working files too)
  kit.py remote stop NAME               stop the job
"""
import argparse, json, os, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__)); PIPE = os.path.join(ROOT, "pipeline"); TOOLS = os.path.join(ROOT, "tools")
# stage -> commands. "@x" sets KIT_SHAPE, "!X=y" sets an environment variable for that command.
STAGES = {
    "fit":   [["prepare_images.py"], ["fit_head.py", "landmarks"], ["fit_head.py", "guess"], ["fit_head.py", "solve"]],
    "shape": [["shape_render.py", "all", "one", "front,mid,side", "A"], ["shape_compare.py", "A", "all", "../out/check_1_raw_fit.jpg"],
              ["shape_refine.py", "0.5", "d3.npy"], ["lips_close.py"], ["shape_apply.py"], ["@refined", "eyelids.py"],
              ["shape_render.py", "shape_v3", "one", "front,mid,side", "D"], ["shape_compare.py", "D", "shape_v3", "../out/check_2_shape.jpg", "--show-eyes"]],
    "skin":  [["skin_light.py"], ["skin_project.py"], ["skin_merge.py"], ["skin_clean.py"], ["skin_maps.py"], ["skin_adjust.py"], ["lash_clean.py"], ["eye_texture.py"],
              ["!NOHAIR=1", "!SC=.5", "!CROP=150,150,1650,1560", "!KIT_SKIN=skin_stage3.png", "!KIT_MESO=meso_lips.png", "render.py", "skin", "front,mid,side", "48", "{exposure}"], ["skin_compare.py"]],
    "hair":  [["hair_measure.py"], ["hair_grow.py"], ["skin_under_hair.py"], ["skin_detail.py"],
              ["!NOHAIR=1", "!SC=.35", "!KIT_SKIN=skin_stage5.png", "render.py", "match", "front,side", "64", "{exposure}"], ["skin_match.py"]],
    "render": [["!SC={scale}", "!CROP=150,150,1650,1560", "render.py", "final", v, "{samples}", "{exposure}"] for v in ("front", "mid", "side")]
              + [["render.py", "blend", "front", "128", "{exposure}"], ["finish.py"]],
}
CHECK = {"shape": "Look at out/check_2_shape.jpg. Approve the shape, with the eyes showing, before going on.",
         "skin": "Look at out/check_3_skin.jpg. Approve the skin colour and eyes before going on. Pores and fine lines come in the hair stage.",
         "render": "Look at out/portrait_front.png, out/portrait_three_quarter.png and out/final_comparison.jpg."}


def paths(name):
    d = os.path.join(ROOT, "characters", name); c = os.path.join(d, "character.json")
    if not os.path.exists(c): sys.exit(f"No characters/{name}/character.json. Start with: kit.py new {name}")
    for s in ("work", "out"): os.makedirs(os.path.join(d, s), exist_ok=True)
    return d, c


def call(name, cmd, folder=PIPE, **fill):
    d, c = paths(name); env = dict(os.environ, KIT_CHARACTER=c, KIT_SHAPE="final", PYTHONUTF8="1", PYTHONPATH=os.pathsep.join([PIPE, os.environ.get("PYTHONPATH", "")])); args = []
    for a in cmd:
        a = a.format(**fill) if fill and "{" in a else a
        if a.startswith("@"): env["KIT_SHAPE"] = a[1:]
        elif a.startswith("!"): k, v = a[1:].split("=", 1); env[k] = v
        else: args.append(a)
    t = time.time(); log = os.path.join(d, "work", "log.txt")
    print("  " + " ".join(args), end=" ", flush=True)
    env["PYTHONUNBUFFERED"] = "1"; said = []
    with open(log, "a", encoding="utf-8") as f:   # written line by line, so a slow step can be watched in work/log.txt
        f.write(f"\n===== {' '.join(args)}\n"); f.flush()
        p = subprocess.Popen([sys.executable, os.path.join(folder, args[0]), *args[1:]], cwd=os.path.join(d, "work"), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout: said.append(line); f.write(line); f.flush()
    said = "".join(said)
    if p.wait():
        print("FAILED\n" + said[-3000:]); sys.exit(f"Stopped at {args[0]}. Full log: {log}")
    print(f"{time.time() - t:.0f}s", flush=True); return said


def fill(c):
    r = c.get("render", {}); return dict(scale=r.get("scale", .7), samples=r.get("samples", 56), exposure=c.get("light", {}).get("exposure", 3.0))


def run(a):
    d, c = paths(a.name); names = list(STAGES); state = os.path.join(d, "work", "done.json")
    done = json.load(open(state)) if os.path.exists(state) else []
    if a.start: done = done[:done.index(names[names.index(a.start)])] if a.start in done else done
    for s in names[:names.index(a.to) + 1]:
        if s in done: print(s, "- already done"); continue
        print(s)
        for cmd in STAGES[s]: call(a.name, cmd, **fill(json.load(open(c, encoding="utf-8"))))
        done.append(s); json.dump(done, open(state, "w"))
        if s in CHECK: print("->", CHECK[s])


def new(a):
    d = os.path.join(ROOT, "characters", a.name)
    if os.path.exists(d): sys.exit(f"characters/{a.name} already exists")
    os.makedirs(os.path.join(d, "images")); e = json.load(open(os.path.join(ROOT, "characters", "example", "character.json"), encoding="utf-8"))
    e["name"] = a.name; e["images"] = {"front": "front.png", "side": "side.png", "mid": "mid.png"}
    for k in ("image_left", "image_right"): e["eyes"].pop(k, None)
    e["eyes"]["gaze_up_degrees"] = 0; e["skin"].update(tone_front_rgb=[1, 1, 1], tone_side_rgb=[1, 1, 1])
    json.dump(e, open(os.path.join(d, "character.json"), "w", encoding="utf-8"), indent=2); print(f"Created characters/{a.name}. Put front, side and mid images in its images folder, or use: kit.py generate {a.name}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("setup")
    for n in ("new", "check", "eyegrid", "measure", "likeness"): s.add_parser(n).add_argument("name")
    z = s.add_parser("lenstest"); z.add_argument("name"); z.add_argument("lens", nargs="+")
    r = s.add_parser("run"); r.add_argument("name"); r.add_argument("--from", dest="start", choices=STAGES); r.add_argument("--to", choices=STAGES, default="render")
    v = s.add_parser("preview"); v.add_argument("name"); v.add_argument("--view", default="front", choices=("front", "mid", "side")); v.add_argument("--scale", default=".45"); v.add_argument("--samples", default="40"); v.add_argument("--sss", action="store_true")
    q = s.add_parser("generate"); q.add_argument("name"); q.add_argument("--describe", required=True); q.add_argument("--tries", type=int, default=2); q.add_argument("--max-images", type=int, default=8); q.add_argument("--hair", choices=("bun", "short", "bald")); q.add_argument("--model"); q.add_argument("--yes", action="store_true", help="skip the cost question")
    for x in (r, v, s.choices["check"], s.choices["eyegrid"], s.choices["measure"], s.choices["likeness"], z): x.add_argument("--remote", action="store_true", help="run on the computer in .remote.json")
    m = s.add_parser("remote"); m.add_argument("action", choices=("setup", "status", "fetch", "stop")); m.add_argument("name", nargs="?"); m.add_argument("--all", action="store_true")
    a = p.parse_args()
    if a.cmd == "remote" or getattr(a, "remote", False):
        sys.path.insert(0, TOOLS); import remote
        if a.cmd == "remote": sys.exit(remote.main(a.action, a.name, a.all))
        paths(a.name); sys.exit(remote.run(a.name, [x for x in sys.argv[1:] if x != "--remote"]))
    if a.cmd == "setup": sys.exit(subprocess.call([sys.executable, os.path.join(TOOLS, "setup_check.py")]))
    if a.cmd == "new": return new(a)
    if a.cmd == "run": return run(a)
    if a.cmd == "check": return print(call(a.name, ["check_images.py"], TOOLS))
    if a.cmd == "eyegrid": return print(call(a.name, ["@refined", "eye_grid.py"], TOOLS))
    if a.cmd == "measure": return print(call(a.name, ["measure.py"], TOOLS))
    if a.cmd == "lenstest": return print(call(a.name, ["lens_test.py", *a.lens], TOOLS).split("RESULT")[-1])
    if a.cmd == "likeness": return print("".join(l for l in call(a.name, ["likeness.py"], TOOLS).splitlines(True) if not l.startswith(("INFO", "WARNING"))))
    if a.cmd == "preview":
        c = json.load(open(paths(a.name)[1], encoding="utf-8"))
        call(a.name, [f"!SC={a.scale}", "!CROP=150,150,1650,1560", "render.py", "preview", a.view, a.samples, str(fill(c)["exposure"]), "{}" if a.sss else '{"sss": 0}'])
        d = paths(a.name)[0]; shutil.copy(os.path.join(d, "work", f"col_preview_{a.view}.png"), os.path.join(d, "out", f"preview_{a.view}.png")); return print(f"wrote out/preview_{a.view}.png")
    if a.cmd == "generate":
        d, c = paths(a.name); x = [sys.executable, os.path.join(TOOLS, "generate_images.py"), c, "--describe", a.describe, "--tries", str(a.tries), "--max-images", str(a.max_images)] + (["--model", a.model] if a.model else []) + (["--hair", a.hair] if a.hair else []) + (["--yes"] if a.yes else [])
        sys.exit(subprocess.call(x))


if __name__ == "__main__":
    main()
