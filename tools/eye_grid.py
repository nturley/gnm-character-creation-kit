"""Enlarge both eyes with a grid in full-image pixels, so the lid edges can be traced into character.json."""
import os
import cv2, numpy as np
from geometry import *

X, P, R, co = view("front"); im = cv2.imread("fr/front.png"); S = 6; out = []
E = CFG.get("eyes", {})
for name, eye in (("image_left", "right_eye"), ("image_right", "left_eye")):
    c = P[g("eyelid_shrinkwrap") & ((C[:, 0] > 0) == (eye == "left_eye"))]; x0, y0 = (c.min(0) - [50, 40]).astype(int); x1, y1 = (c.max(0) + [50, 40]).astype(int)
    a = cv2.resize(im[y0:y1, x0:x1], None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    for x in range((x0 // 10 + 1) * 10, x1, 10):
        cv2.line(a, ((x - x0) * S, 0), ((x - x0) * S, a.shape[0]), (255, 255, 255) if x % 50 == 0 else (150, 150, 150), 1)
        if x % 20 == 0: cv2.putText(a, str(x), ((x - x0) * S + 2, 14), 0, .45, (0, 255, 255), 1, cv2.LINE_AA)
    for y in range((y0 // 10 + 1) * 10, y1, 10):
        cv2.line(a, (0, (y - y0) * S), (a.shape[1], (y - y0) * S), (255, 255, 255) if y % 50 == 0 else (150, 150, 150), 1)
        cv2.putText(a, str(y), (2, (y - y0) * S - 3), 0, .45, (0, 255, 255), 1, cv2.LINE_AA)
    for k, col in (("upper", (80, 220, 60)), ("lower", (60, 160, 255))):
        if E.get(name): cv2.polylines(a, [((np.array(E[name][k], float) - [x0, y0]) * S).astype(np.int32)], False, col, 2, cv2.LINE_AA)
    cv2.putText(a, name, (10, a.shape[0] - 12), 0, .9, (0, 255, 255), 2, cv2.LINE_AA); out.append(a)
h = max(a.shape[0] for a in out); out = [cv2.copyMakeBorder(a, 0, h - a.shape[0], 0, 8, cv2.BORDER_CONSTANT) for a in out]
cv2.imwrite("../out/eye_grid.png", np.hstack(out)); print("wrote out/eye_grid.png  (green = traced upper lid, orange = traced lower lid)")
