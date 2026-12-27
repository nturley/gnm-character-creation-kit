"""Find the Gemini key: the GEMINI_API_KEY variable if set, otherwise the file ~/.config/gemini/key. Never print it."""
import os

FILE = os.path.join(os.path.expanduser("~"), ".config", "gemini", "key")


def find():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key and os.path.exists(FILE): key = open(FILE, encoding="utf-8-sig").read().strip()
    return key or None
