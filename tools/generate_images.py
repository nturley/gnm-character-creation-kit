"""Make matching front, side and three-quarter images with the Gemini API. The key is only read, never stored or printed (see gemini_key.py)."""
import argparse, base64, json, mimetypes, os, sys
import gemini_key

p = argparse.ArgumentParser(); p.add_argument("character"); p.add_argument("--describe", required=True); p.add_argument("--tries", type=int, default=2); p.add_argument("--max-images", type=int, default=8); p.add_argument("--model", default=os.environ.get("KIT_IMAGE_MODEL", "gemini-nano-banana-2.1")); p.add_argument("--size", default="2K"); p.add_argument("--hair", choices=("bun", "short", "bald")); p.add_argument("--yes", action="store_true"); a = p.parse_args()
style = a.hair or json.load(open(a.character, encoding="utf-8")).get("hair", {}).get("style", "bun")
HAIR = {"bun": "Hair slicked back tightly into a small bun high on the back of the head, with the whole hairline, both ears, the jawline and the neck clear and no loose strands.",
        "short": "Short, neatly cropped hair, about 3 cm on top and very short at the sides and back, combed back off the forehead, with the whole hairline, both ears, the jawline and the neck clear. Clean-shaven, no beard or stubble.",
        "bald": "Completely bald with a smooth clean-shaven scalp, both ears, the jawline and the neck clear. Clean-shaven, no beard or stubble."}[style]
LOOK = ("No makeup, no retouching: visible pores, fine lines and small natural imperfections. " + HAIR + " Bare neck and shoulders, plain dark strapless or tank top. "
        "Completely flat, shadowless frontal light, equal on both sides, no shiny highlights. Plain mid-gray background. 85mm lens, camera at eye level 2 meters away, everything in sharp focus. Vertical 3:4.")
SAME = "The exact same person as in the attached image. Same facial proportions, nose, lips, chin, jaw, ear, skin and age. Do not beautify or idealize. Neutral expression, mouth closed, head level. Same head size, distance and lens as the attached image. "
SHOTS = [("front", f"Photorealistic studio portrait of a fictional person who does not resemble any real person or celebrity: {a.describe}. Subtle natural asymmetry. Head, full neck and tops of shoulders in frame, centered, facing the camera directly, head level, eyes looking into the lens, neutral relaxed expression, mouth closed. {LOOK}"),
         ("side", f"{SAME}True 90-degree side profile with the nose pointing to the LEFT edge of the frame, only one eye visible, looking straight ahead. {LOOK}"),
         ("mid", f"{SAME}Three-quarter view, the camera moved 45 degrees so the nose points toward the LEFT edge of the frame. {LOOK}")]
n = len(SHOTS) * a.tries
if n > a.max_images: sys.exit(f"{n} images would pass the limit of {a.max_images}. Lower --tries or raise --max-images.")
if not gemini_key.find(): sys.exit(f"No Gemini key. Put it in {gemini_key.FILE} (outside this public repo). Never put it in a file here or in a chat.")
if not a.yes and input(f"Make {n} images with {a.model}? This is billed to your Gemini account. [y/N] ").strip().lower() != "y": sys.exit("Nothing generated.")
from google import genai
client = genai.Client(api_key=gemini_key.find()); out = os.path.join(os.path.dirname(a.character), "images"); os.makedirs(out, exist_ok=True); cfg = json.load(open(a.character, encoding="utf-8"))


def make(prompt, refs):
    parts = [{"type": "text", "text": prompt}] + [{"type": "image", "data": base64.b64encode(open(r, "rb").read()).decode(), "mime_type": mimetypes.guess_type(r)[0]} for r in refs]
    r = client.interactions.create(model=a.model, input=parts, response_format={"type": "image", "aspect_ratio": "3:4", "image_size": a.size})
    if not r.output_image: raise RuntimeError("the model returned no image")
    return base64.b64decode(r.output_image.data), (getattr(r.output_image, "mime_type", "") or "image/png")


front = None
for name, prompt in SHOTS:
    for t in range(a.tries):
        data, mime = make(prompt, [front] if front else []); f = os.path.join(out, f"{name}_{t + 1}{mimetypes.guess_extension(mime) or '.png'}"); open(f, "wb").write(data); print("wrote", os.path.relpath(f))
        if name == "front" and front is None: front = f
    cfg["images"][name] = os.path.basename([x for x in sorted(os.listdir(out)) if x.startswith(name + "_1.")][0])
cfg["images"].pop("video", None); cfg.setdefault("hair", {})["style"] = style; json.dump(cfg, open(a.character, "w", encoding="utf-8"), indent=2)
print("character.json now points at the first try of each view. Look at all of them, choose the best, then run: kit.py check NAME")
