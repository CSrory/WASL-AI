"""Match Arabic text against the signs that actually exist in the data."""
import re

from app.labels import LABELS

_DIACRITICS = re.compile(r"[ً-ْٰـ]")  # تشكيل وتطويل
# صور الألف في ArASL إشارة واحدة؛ والهمزة على الواو/الياء تُهجّى بحرفها
_NORMALIZE = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ؤ": "و", "ئ": "ي"})
_PUNCT = re.compile(r"[\s\.,،؛;:!?؟\"'«»()\[\]\-ـ…/]+")
SUPPORTED = set(LABELS)


def normalize(text: str) -> str:
    return _DIACRITICS.sub("", text).translate(_NORMALIZE)


def split_words(text: str):
    return [w for w in _PUNCT.split(text.strip()) if w]


def word_tokens(word: str):
    """Return (signs found in ArASL, characters with no sign in ArASL)."""
    word = normalize(word)
    signs, missing, i = [], [], 0
    if word.startswith("ال") and len(word) > 2:
        signs.append("ال")
        i = 2
    while i < len(word):
        if word[i:i + 2] == "لا":
            signs.append("لا")
            i += 2
            continue
        ch = word[i]
        (signs if ch in SUPPORTED else missing).append(ch)
        i += 1
    return signs, missing


def analyze(text: str, word_lookup=None):
    """Per-word match against the data: a word sign if one exists, else letter-by-letter spelling."""
    result = []
    for w in split_words(text):
        sign_file = word_lookup(w) if word_lookup else None
        if sign_file:
            result.append({"word": w, "kind": "word", "file": sign_file, "signs": [], "missing": []})
            continue
        signs, missing = word_tokens(w)
        if not signs:
            kind = "none"
        elif missing:
            kind = "partial"
        else:
            kind = "spelled"
        result.append({"word": w, "kind": kind, "file": None, "signs": signs, "missing": missing})
    return result


def spell(text: str, limit=None):
    """Words → lists of supported letter signs."""
    out, count = [], 0
    for item in analyze(text):
        signs = item["signs"]
        if limit is not None:
            signs = signs[: max(0, limit - count)]
        if signs:
            out.append(signs)
            count += len(signs)
        if limit is not None and count >= limit:
            break
    return out
