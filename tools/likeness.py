"""Is it still the same face? Finds the same landmarks in the source image and in the render, and compares each feature in mm.
The landmark model's own habits mostly cancel out because it reads both. "noise" is the difference it reports between the
source image and a copy of that image at the render's resolution, so anything near the noise is not a real difference.
   likeness.py [tag]   (tag of the render: final or preview)"""
import sys
from geometry import *
from fit_lib import pre1, pickle

tag = sys.argv[1] if len(sys.argv) > 1 else "final"; X0, Y0, X1, Y1 = 150, 150, 1650, 1560; LIMIT = 1.5
views = [v for v in ("front", "mid", "side") if os.path.exists(f"col_{tag}_{v}.png")]
if not views: sys.exit("Render first: kit.py run <character>")
names = []
for v in views:
    a = cv2.imread(f"fr/{v}.png"); r = cv2.imread(f"col_{tag}_{v}.png", -1).astype(np.float32); h, w = r.shape[:2]; bg = np.median(a[:200].reshape(-1, 3), 0)
    al = r[..., 3:] / 255; r = r[..., :3] * al + bg * (1 - al); low = cv2.resize(a[Y0:Y1, X0:X1], (w, h), interpolation=cv2.INTER_AREA)
    for kind, im in (("render", r), ("copy", low)):
        full = np.empty((2304, 1728, 3), np.uint8); full[:] = bg.astype(np.uint8); full[Y0:Y1, X0:X1] = cv2.resize(im.clip(0, 255).astype(np.uint8), (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(f"fr/like_{kind}_{v}.png", full); names.append(f"like_{kind}_{v}")
    src = a.copy(); keep = src[Y0:Y1, X0:X1].copy(); src[:] = bg.astype(np.uint8); src[Y0:Y1, X0:X1] = keep; cv2.imwrite(f"fr/like_source_{v}.png", src); names.append(f"like_source_{v}")
saved = f"likeness_{tag}.pkl"   # finding landmarks is the slow part, so keep them until a render or this script's inputs change
if not os.path.exists(saved) or os.path.getmtime(saved) < max(os.path.getmtime(f) for v in views for f in (f"col_{tag}_{v}.png", f"fr/{v}.png")): pre1(names, saved)
o, _ = pickle.load(open(saved, "rb")); pts = dict(zip(names, np.asarray(o.points)[0, :, 0])); LM = np.load("lmi.npy"); at = lambda k: g(k)[LM]
# her left is image right in the front view
PARTS = {"left eye": at("left_eye"), "right eye": at("right_eye"), "left eye area": at("left_orbital_region"), "right eye area": at("right_orbital_region"), "left brow": at("left_brow_region"), "right brow": at("right_brow_region"),
         "nose": at("nose_region"), "upper lip": at("upper_lip"), "lower lip": at("lower_lip"), "chin": at("chin_region"), "left cheek": at("left_cheek_region"), "right cheek": at("right_cheek_region"), "left jaw side": at("left_parotid_region"), "right jaw side": at("right_parotid_region")}
span = lambda p, m, ax: float(np.ptp(p[m][:, ax])); mid = lambda p, k, ax: float(p[PARTS[k]][:, ax].mean()); lips = PARTS["upper lip"] | PARTS["lower lip"]
SIZES = {"eye spacing": lambda p: mid(p, "left eye", 0) - mid(p, "right eye", 0), "nose width": lambda p: span(p, PARTS["nose"], 0), "mouth width": lambda p: span(p, lips, 0), "lip height": lambda p: span(p, lips, 1),
         "brow to eye": lambda p: (mid(p, "left eye", 1) + mid(p, "right eye", 1) - mid(p, "left brow", 1) - mid(p, "right brow", 1)) / 2, "eye to nose base": lambda p: float(p[PARTS["nose"]][:, 1].max()) - (mid(p, "left eye", 1) + mid(p, "right eye", 1)) / 2,
         "nose base to mouth": lambda p: float(p[lips][:, 1].mean() - p[PARTS["nose"]][:, 1].max()), "mouth to chin": lambda p: float(p[PARTS["chin"]][:, 1].max() - p[lips][:, 1].mean())}
out, PIC = {}, []
for v in views:
    X, P, R, co = view(v); mm = D["F"][nm.index(v)][0] / X[mask][:, 2].mean() / 1000; seen = co[LM] > .25; s, r, c = (pts[f"like_{k}_{v}"] for k in ("source", "render", "copy")); face = g("hockey_mask")[LM] & seen
    d, n = ((q - s - np.median((q - s)[face], 0)) / mm for q in (r, c)); res = {"overall mm": float(np.linalg.norm(d[face], axis=1).mean()), "noise mm": float(np.linalg.norm(n[face], axis=1).mean()), "parts": {}, "sizes": {}}
    print(f"\n{v}: features are {res['overall mm']:.2f} mm off on average (noise {res['noise mm']:.2f})\n   {'':20s}right   down    off  noise")
    for k, m in PARTS.items():
        m = m & (seen if k not in ("left eye", "right eye") else seen | (v == "front"))
        if m.sum() < 4: continue
        e, z = d[m].mean(0), np.linalg.norm(n[m].mean(0)); off = float(np.linalg.norm(e)); res["parts"][k] = [round(float(q), 2) for q in (*e, off, z)]; print(f"   {k:18s}{e[0]:+7.2f}{e[1]:+7.2f}{off:7.2f}{z:7.2f}{'   <-- check' if off > LIMIT else ''}")
    if v == "front":
        print(f"   {'':20s}image  render   diff  noise")
        for k, f in SIZES.items():
            A, B, Z = f(s) / mm, f(r) / mm, abs(f(c) - f(s)) / mm; res["sizes"][k] = [round(q, 2) for q in (A, B, B - A, Z)]; print(f"   {k:18s}{A:7.1f}{B:8.1f}{B - A:+7.2f}{Z:7.2f}{'   <-- check' if abs(B - A) > LIMIT else ''}")
    # picture: image landmarks green, render landmarks red, on the source image
    im = cv2.imread(f"fr/like_source_{v}.png"); show = seen & g("skin_exterior")[LM] & ~g("ears")[LM]; rr = r - np.median((r - s)[face], 0)
    for p, q in zip(s[show], rr[show]): cv2.line(im, tuple(int(z) for z in p), tuple(int(z) for z in q), (255, 255, 255), 2, cv2.LINE_AA); cv2.circle(im, tuple(int(z) for z in p), 4, (80, 220, 60), -1, cv2.LINE_AA); cv2.circle(im, tuple(int(z) for z in q), 4, (50, 60, 240), -1, cv2.LINE_AA)
    out[v] = res; PIC.append(im[250:1560, 250:1500])
cv2.imwrite("../out/likeness.jpg", cv2.resize(np.hstack(PIC), None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA)); json.dump(out, open("../out/likeness.json", "w"), indent=1, default=float); print("\nwrote out/likeness.jpg (green = source image, red = render) and out/likeness.json")
