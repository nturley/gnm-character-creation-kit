"""Bring the stills and video frames to one 1728 x 2304 canvas, keeping the optical centre in the middle."""
import json, os, sys
import cv2, numpy as np

W, H = 1728, 2304
cfg = json.load(open(os.environ["KIT_CHARACTER"], encoding="utf-8"))
img = cfg["images"]
base = os.path.join(os.path.dirname(os.environ["KIT_CHARACTER"]), "images")


def to_canvas(a):
    h, w = a.shape[:2]
    if w / h > W / H:                       # too wide: trim the sides equally
        n = round(h * W / H); x = (w - n) // 2; a = a[:, x:x + n]
    elif w / h < W / H:                     # too tall: trim top and bottom equally
        n = round(w * H / W); y = (h - n) // 2; a = a[y:y + n]
    big = a.shape[0] > H
    return cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA if big else cv2.INTER_CUBIC)


def read(name):
    a = cv2.imread(os.path.join(base, name))
    if a is None:
        sys.exit(f"Can't read images/{name}")
    return a


os.makedirs("fr", exist_ok=True)
for v in ("front", "side"):
    cv2.imwrite(f"fr/{v}.png", to_canvas(read(img[v])))
views = ["front", "side"]
if img.get("mid"):
    cv2.imwrite("fr/mid.png", to_canvas(read(img["mid"]))); views.append("mid")
if img.get("video"):
    cap = cv2.VideoCapture(os.path.join(base, img["video"])); frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    if not frames:
        sys.exit(f"Can't read images/{img['video']}")
    a, b = img.get("video_range", [0.31, 0.88]); n = img.get("video_frames", 8)
    for i, t in enumerate(np.linspace(a, b, n)):
        cv2.imwrite(f"fr/f{i}.png", to_canvas(frames[min(len(frames) - 1, round(t * (len(frames) - 1)))])); views.append(f"f{i}")
    if "mid" not in views:
        cv2.imwrite("fr/mid.png", to_canvas(frames[round(img.get("video_mid", 0.5) * (len(frames) - 1))])); views.insert(2, "mid")
if "mid" not in views:
    sys.exit("Need a three-quarter view: set images.mid (a still) or images.video (an orbit clip) in character.json")
json.dump(views, open("views.json", "w"))
print("views:", *views)
