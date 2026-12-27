"""Numbers to back up the eye: colour, shadow and skin-texture match of the last render against the images.
   'image/render' pairs should be close to equal."""
import sys
from geometry import *

tag = sys.argv[1] if len(sys.argv) > 1 else "final"; crop = (150, 150, 1650, 1560); w3 = np.array([.25, .65, .1])
for v in ("front", "side"):
    c = cv2.imread(f"col_{tag}_{v}.png", -1)
    if c is None: sys.exit("Render first: kit.py run <character>")
    a = cv2.imread(f"fr/{v}.png"); x0, y0, x1, y1 = crop if tag == "final" else (0, 0, 1728, 2304)
    h = np.load(f"mask_{v}.npz"); m = ((h["sk"] > 0) & (h["hide"] == 0)).astype(np.uint8)[y0:y1, x0:x1]; a = a[y0:y1, x0:x1]; c = cv2.resize(c, a.shape[1::-1], interpolation=cv2.INTER_AREA)
    m = (cv2.erode(m, np.ones((9, 9))) > 0) & (c[..., 3] > 250); m[max(0, 1300 - y0):] = 0
    p, q = lin(a[m][:, ::-1] / 255.), lin(c[m][:, 2::-1] / 255.); print(v, "image/render colour (R G B):", (np.median(p, 0) / np.median(q, 0)).round(2))
    if v == "front":
        X, P, R, co = view(v); f = lambda k: np.log(lin(cv2.cvtColor(k, 6) / 255.) + .01).astype(np.float32); A, B = f(a), f(c[..., :3])
        for part in ("forehead_region", "left_cheek_region", "right_cheek_region", "nose_region", "chin_region"):
            u = P[g(part) & (co > .75)] - [x0, y0]; cx, cy = np.median(u, 0).astype(int); sl = np.s_[cy - 40:cy + 40, cx - 45:cx + 45]
            print("   texture", part.replace("_region", "").ljust(12), *(f"{n} {100 * (cv2.GaussianBlur(A, (0, 0), l) - cv2.GaussianBlur(A, (0, 0), u_))[sl].std():.1f}/{100 * (cv2.GaussianBlur(B, (0, 0), l) - cv2.GaussianBlur(B, (0, 0), u_))[sl].std():.1f}" for n, l, u_ in (("fine", .6, 1.6), ("medium", 1.6, 4), ("coarse", 4, 10))))
