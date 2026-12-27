"""Do the front and side images show the same face at the same scale? Compares feature heights, using GNM's own landmarks."""
import json, os, subprocess, sys
import cv2, numpy as np

subprocess.check_call([sys.executable, os.path.join(os.environ["PYTHONPATH"].split(os.pathsep)[0], "prepare_images.py")], stdout=subprocess.DEVNULL)
from fit_lib import *
names = ["front", "side"]; pre1(names, "check.pkl"); o, _ = pickle.load(open("check.pkl", "rb"))
idx = np.asarray(o.landmarks.correspondences.indices); pts = np.asarray(o.points)[0, :, 0]; VN = [str(x) for x in gnm_np.vertex_group_names]; G = np.asarray(gnm_np.vertex_groups); G = G if G.shape[0] == len(VN) else G.T
val = {}
for n, p in zip(names, pts):
    y = lambda k, f: float(f(p[G[VN.index(k)][idx] > .5][:, 1])); val[n] = dict(nose_base=y("nose_region", np.max), mouth=(y("upper_lip", np.mean) + y("lower_lip", np.mean)) / 2, chin=y("chin_region", np.max), eyes=y("left_eye", np.mean) if (G[VN.index("left_eye")][idx] > .5).any() else y("left_brow_region", np.mean))
a, b = val["front"], val["side"]; size = a["chin"] - a["eyes"]; off = b["chin"] - a["chin"]; scale = (b["chin"] - b["eyes"]) / size; worst = 0
print(f"side/front face size {scale:.3f} (1.0 is perfect; the fit can absorb a few percent)")
for k in ("eyes", "nose_base", "mouth", "chin"):
    d = (b[k] - b["eyes"]) / scale - (a[k] - a["eyes"]); worst = max(worst, abs(d) / size); print(f"  {k:10s} differs by {100 * d / size:+.1f}% of the eye-to-chin height")
L = [cv2.cvtColor(cv2.imread(f"fr/{n}.png"), cv2.COLOR_BGR2LAB)[..., 0].astype(float) for n in names]; p = pts[0]; cx = np.median(p[:, 0]); r = [L[0][int(y), int(x)] for x, y in p if x > cx + 40 and y < a["chin"]]; l = [L[0][int(y), int(x)] for x, y in p if x < cx - 40 and y < a["chin"]]
print(f"front light, left/right brightness ratio {np.median(l) / np.median(r):.2f} (nearer 1.0 is easier to clean up)")
print("RESULT:", "good match" if worst < .03 else "usable, check by eye" if worst < .06 else "poor match - make another side view")
