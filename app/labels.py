"""Arabic labels for the 32 ArASL classes.

The Hugging Face dataset stores class names in alphabetical order (0 = ain).
Each index is mapped by *name*, not by hand-written position, so a reordering
in the dataset cannot silently shift every letter.
"""

# اسم الفئة في ArASL ← الحرف العربي
NAME_TO_AR = {
    "ain": "ع", "al": "ال", "aleff": "ا", "bb": "ب", "dal": "د", "dha": "ظ",
    "dhad": "ض", "fa": "ف", "gaaf": "ق", "ghain": "غ", "ha": "ه", "haa": "ح",
    "jeem": "ج", "kaaf": "ك", "khaa": "خ", "la": "لا", "laam": "ل", "meem": "م",
    "nun": "ن", "ra": "ر", "saad": "ص", "seen": "س", "sheen": "ش",
    "ta": "ت", "taa": "ط", "thaa": "ث", "thal": "ذ", "toot": "ة",
    "waw": "و", "ya": "ي", "yaa": "ى", "zay": "ز",
}

HF_NAMES = sorted(NAME_TO_AR)          # ترتيب الفئات في Hugging Face
LABELS = [NAME_TO_AR[n] for n in HF_NAMES]


def labels_from_dataset(ds):
    """Build the index→letter list from the dataset's own class names when available."""
    feature = getattr(ds, "features", {}).get("label")
    names = getattr(feature, "names", None)
    if names and all(n.strip() in NAME_TO_AR for n in names):
        return [NAME_TO_AR[n.strip()] for n in names]
    return LABELS
