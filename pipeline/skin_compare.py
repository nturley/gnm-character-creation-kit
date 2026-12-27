"""Source images next to the head with skin and eyes but no hair, so the skin can be judged before hair is grown.
Pores and fine lines go on later (skin_detail.py, in the hair stage), so expect this to look too smooth."""
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

x0, y0, x1, y1 = 150, 150, 1650, 1560; cols = []
for v, label in (("front", "Front"), ("mid", "Three-quarter"), ("side", "Side")):
    a = cv2.imread(f"fr/{v}.png")[y0:y1, x0:x1]; r = cv2.imread(f"col_skin_{v}.png", -1).astype(np.float32); h, w = r.shape[:2]
    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA); al = r[..., 3:] / 255; bg = np.median(a[:h // 12].reshape(-1, 3), 0)
    cols.append(np.vstack([a, np.full((8, w, 3), 28, np.uint8), (r[..., :3] * al + bg * (1 - al)).clip(0, 255).astype(np.uint8)])); H = h
gap = np.full((cols[0].shape[0], 8, 3), 28, np.uint8); I = Image.fromarray(np.hstack([cols[0], gap, cols[1], gap, cols[2]])[..., ::-1])
d = ImageDraw.Draw(I); font = ImageFont.load_default(24)
for r, t in enumerate(("Source image", "Skin and eyes, no hair or fine detail yet")):
    for k, l in enumerate(("Front", "Three-quarter", "Side")): d.text((k * (w + 8) + 14, r * (H + 8) + 10), f"{t} · {l}", font=font, fill="white", stroke_width=2, stroke_fill=(40, 40, 40))
I.save("../out/check_3_skin.jpg", quality=93); print("wrote out/check_3_skin.jpg", I.size)
