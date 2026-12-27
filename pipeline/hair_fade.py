"""Short hair often fades into the skin at the sides, too light for the dark-hair test. Used by shape_compare and hair_measure."""
import cv2, numpy as np


def add_faded_sides(hair, L, skin, body, lowest):
    """Grow `hair` into touching areas that are weakly tinted for their brightness and darker than lit skin (shine is brighter).
    L is the image in LAB, skin and body are masks, and nothing below row `lowest` counts."""
    if not hair.any(): return hair
    f = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), 9); tint = np.hypot(f(L[..., 1]) - 128, f(L[..., 2]) - 128); light = f(L[..., 0])
    lit = np.median(L[..., 0][(skin > 0) & (L[..., 0] > 90)]); near = cv2.dilate(hair, np.ones((25, 25), np.uint8))
    fade = ((tint < .145 * light) & (light < .93 * lit) & (f(body) > .8) & (np.arange(len(L))[:, None] < lowest)).astype(np.uint8); fade = cv2.morphologyEx(fade, cv2.MORPH_OPEN, np.ones((21, 21), np.uint8))
    n, l, st, _ = cv2.connectedComponentsWithStats(fade | near); return ((l == l[hair > 0][0]) & ((fade | hair) > 0)).astype(np.uint8)
