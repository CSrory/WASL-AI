"""Avatar dictionary: recorded sentence motions in data/avatar/*.json.

Each file is produced by extract_sentences.py from a real video. The avatar
only ever replays one of these recordings; a sentence without a recording
falls back to letter spelling.
"""
import json
from functools import lru_cache
from pathlib import Path

from app.spelling import normalize, split_words

AVATAR_DIR = Path(__file__).resolve().parents[1] / "data" / "avatar"


def _key(words):
    # matching only: ignore ى/ي and ة/ه spelling differences
    return tuple(normalize(w).replace("ى", "ي").replace("ة", "ه") for w in words)


@lru_cache(maxsize=2)
def _load(mtime: float):
    clips = {}
    if AVATAR_DIR.exists():
        for f in sorted(AVATAR_DIR.glob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            label = data.get("label") or f.stem.replace("_", " ")
            data["label"] = label
            clips[_key(split_words(label))] = data
    return clips


def avatar_clips():
    mtime = max((f.stat().st_mtime for f in AVATAR_DIR.glob("*.json")), default=0.0) if AVATAR_DIR.exists() else 0.0
    return _load(mtime)


def split_by_sentences(text):
    """Split text into [("sentence", clip) | ("text", str)], longest recorded sentence first."""
    clips = avatar_clips()
    words = split_words(text)
    keys = sorted(clips, key=len, reverse=True)
    out, buf, i = [], [], 0
    while i < len(words):
        hit = next((k for k in keys if _key(words[i:i + len(k)]) == k), None)
        if hit:
            if buf:
                out.append(("text", " ".join(buf))); buf = []
            out.append(("sentence", clips[hit]))
            i += len(hit)
        else:
            buf.append(words[i]); i += 1
    if buf:
        out.append(("text", " ".join(buf)))
    return out
