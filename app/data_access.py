from functools import lru_cache

from datasets import load_dataset

from app.labels import LABELS, labels_from_dataset

DATASET_ID = "pain/ArASL_Database_Grayscale"


@lru_cache(maxsize=1)
def get_dataset():
    """Load the public ArASL split once; Hugging Face caches it locally."""
    return load_dataset(DATASET_ID, split="train")


def image_column(ds):
    for name in ("image", "img"):
        if name in ds.column_names:
            return name
    raise ValueError(f"لم أجد عمود الصور في مجموعة البيانات: {ds.column_names}")


@lru_cache(maxsize=1)
def _first_row_per_class():
    """Index of the first row of every class, read from the label column only (no image decoding)."""
    ds = get_dataset()
    first = {}
    for row_idx, label in enumerate(ds["label"]):
        first.setdefault(int(label), row_idx)
        if len(first) == len(LABELS):
            break
    return first


@lru_cache(maxsize=1)
def dataset_labels():
    return labels_from_dataset(get_dataset())


def class_index(letter):
    labels = dataset_labels()
    return labels.index(letter) if letter in labels else None


@lru_cache(maxsize=64)
def first_sample(target_index):
    """One decoded reference image per class, cached for repeated UI requests."""
    if target_index is None:
        return None
    row_idx = _first_row_per_class().get(int(target_index))
    if row_idx is None:
        return None
    ds = get_dataset()
    return ds[row_idx][image_column(ds)].convert("RGB")


def image_for_letter(letter):
    return first_sample(class_index(letter))
