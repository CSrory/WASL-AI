"""Optional word-level sign dictionary (images/GIFs in data/word_signs/<word>.gif).

ArASL has letters only, so this folder is empty by default. Only files that
exist here are ever shown as a word sign; nothing is generated or guessed.
"""
from functools import lru_cache
from pathlib import Path

from app.spelling import normalize

WORD_DIR = Path(__file__).resolve().parents[1] / "data" / "word_signs"
EXTENSIONS = (".gif", ".png", ".jpg", ".jpeg", ".webp")


@lru_cache(maxsize=1)
def _index(mtime: float):
    found = {}
    if WORD_DIR.exists():
        for f in WORD_DIR.iterdir():
            if f.suffix.lower() in EXTENSIONS:
                found[normalize(f.stem)] = f
    return found


def word_sign(word: str):
    mtime = WORD_DIR.stat().st_mtime if WORD_DIR.exists() else 0.0
    return _index(mtime).get(normalize(word))


def dictionary_size() -> int:
    mtime = WORD_DIR.stat().st_mtime if WORD_DIR.exists() else 0.0
    return len(_index(mtime))
