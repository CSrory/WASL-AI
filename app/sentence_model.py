"""Patient-sentence recogniser.

Two independent checks must agree before a sentence is accepted:

1. A small GRU classifier (trained with many "other" movements) picks the most
   likely patient sentence.
2. DTW template matching compares the movement with the recorded clip(s) of
   that sentence. The distance must be below a per-sentence threshold that was
   calibrated at training time (augmented copies of the sentence vs. random /
   foreign movements).

Live recognition looks at several window lengths ending "now", so a short
sign like «لا» is caught without waiting for the hands to drop.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from app.landmarks import FEATURE_DIM, SEQ_LEN, frame_has_hands, mirror_frames, sequence_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "sentences.pt"
META_PATH = ROOT / "models" / "sentences.json"
TEMPLATE_PATH = ROOT / "models" / "sentence_templates.npz"

LIVE_FPS = 16                                   # the browser samples landmarks at ~16 fps
WINDOWS_S = (1.0, 1.4, 1.8, 2.4, 3.0, 3.8, 4.6)  # window lengths tried, in seconds
MIN_PROB = 0.80                                 # classifier confidence needed
FAST_PROB = 0.92                                # accept on a single look when this sure…
FAST_DTW = 0.80                                 # …and this close to the template (fraction of threshold)

# DTW weights: hands matter most, body a little, presence flags a little
_W = np.ones(FEATURE_DIM, np.float32)
_W[:14] = 0.6
_W[14:-2] = 1.4
_W[-2:] = 0.8


class SentenceNet(nn.Module):
    def __init__(self, num_classes, hidden=96):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(FEATURE_DIM, hidden), nn.ReLU(), nn.Dropout(0.2))
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden * 2, num_classes))

    def forward(self, x):
        h, _ = self.gru(self.inp(x))
        return self.out(h.mean(dim=1))


# ---------------------------------------------------------------- DTW
def dtw_distance(a, b, band=8):
    """Mean weighted frame distance along the best DTW path (Sakoe-Chiba band)."""
    a = np.asarray(a, np.float32) * _W
    b = np.asarray(b, np.float32) * _W
    n, m = len(a), len(b)
    cost = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    acc = np.full((n + 1, m + 1), np.inf, np.float32)
    steps = np.zeros((n + 1, m + 1), np.int32)
    acc[0, 0] = 0
    for i in range(1, n + 1):
        lo, hi = max(1, i - band), min(m, i + band)
        for j in range(lo, hi + 1):
            choices = (acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1])
            k = int(np.argmin(choices))
            prev = ((i - 1, j - 1), (i - 1, j), (i, j - 1))[k]
            acc[i, j] = cost[i - 1, j - 1] + choices[k]
            steps[i, j] = steps[prev] + 1
    return float(acc[n, m] / max(1, steps[n, m]))


def nearest_template(seq, templates):
    return min((dtw_distance(seq, t) for t in templates), default=np.inf)


# ---------------------------------------------------------------- loading
def load_sentence_model():
    """Returns a dict with model, meta, templates — or None if not trained."""
    if not (MODEL_PATH.exists() and META_PATH.exists()):
        return None
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    model = SentenceNet(len(meta["labels"]))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    templates = {}
    if TEMPLATE_PATH.exists():
        data = np.load(TEMPLATE_PATH, allow_pickle=False)
        for key in data.files:                     # keys look like "<label>__<i>"
            label = key.rsplit("__", 1)[0]
            templates.setdefault(label, []).append(data[key])
    return {"model": model, "meta": meta, "templates": templates}


def _probs(loaded, seqs):
    x = torch.from_numpy(np.stack(seqs).astype(np.float32))
    with torch.inference_mode():
        return torch.softmax(loaded["model"](x), dim=1).numpy()


def predict_sentence(frames, loaded):
    """Whole-clip prediction (used by the checker). Returns (label, prob, scores)."""
    seq = sequence_features(frames, loaded["meta"]["seq_len"])
    p = _probs(loaded, [seq])[0]
    labels = loaded["meta"]["labels"]
    i = int(p.argmax())
    return labels[i], float(p[i]), dict(zip(labels, map(float, p)))


DUR_RANGE = (0.55, 1.9)   # a window must last 0.55–1.9× the recorded sign


def verify(seq, label, loaded):
    """DTW distance to the sentence's templates as a fraction of its threshold (≤1 = match)."""
    thr = loaded["meta"].get("dtw_threshold", {}).get(label)
    temps = loaded["templates"].get(label)
    if not thr or not temps:
        return None
    return nearest_template(seq, temps) / thr


def recognize(frames, loaded, tolerance=1.0):
    """Live recognition over several windows ending at the newest frame.

    Returns {"label", "prob", "match", "accepted", "fast"} for the best candidate
    (label is None when nothing looks like a patient sentence).
    """
    labels = loaded["meta"]["labels"]
    seq_len = loaded["meta"]["seq_len"]
    frames = [f for f in frames if f is not None]
    durations = loaded["meta"].get("durations", {})
    cands, secs = [], []
    for sec in WINDOWS_S:
        n = int(sec * LIVE_FPS)
        if n > len(frames) + 2:
            break
        win = frames[-n:]
        if sum(frame_has_hands(f) for f in win) < max(4, 0.5 * len(win)):
            continue
        cands.append(sequence_features(win, seq_len))
        secs.append(sec)
    if not cands:
        return {"label": None, "prob": 0.0, "match": None, "accepted": False, "fast": False}
    probs = _probs(loaded, cands)
    best = {"label": None, "prob": 0.0, "match": None, "accepted": False, "fast": False}
    for seq, sec, p in zip(cands, secs, probs):
        i = int(p.argmax())
        lab, prob = labels[i], float(p[i])
        d = durations.get(lab)
        if lab.startswith("_") or prob < MIN_PROB or (d and not DUR_RANGE[0] * d <= sec <= DUR_RANGE[1] * d):
            if best["label"] is None and prob > best["prob"]:
                best.update(label=None, prob=prob)
            continue
        match = verify(seq, lab, loaded)
        ok = match is not None and match <= tolerance
        cand = {"label": lab, "prob": prob, "match": match, "accepted": ok,
                "fast": ok and prob >= FAST_PROB and match <= FAST_DTW * tolerance}
        key = (cand["accepted"], -(match if match is not None else 9), prob)
        bkey = (best["accepted"], -(best["match"] if best["match"] is not None else 9), best["prob"])
        if best["label"] is None or key > bkey:
            best = cand
    return best


def recognize_segment(frames, loaded, tolerance=1.4):
    """One explicitly recorded sign (start → hands down). Compares it with every patient
    sentence and returns the closest one, plus a ranking.

    Because the user pressed «ابدأ» on purpose, random-movement false alarms are far less
    likely, so the nearest template decides and the classifier is only reported.
    """
    labels = loaded["meta"]["labels"]
    frames = [f for f in frames if f is not None]
    if sum(frame_has_hands(f) for f in frames) < 6:
        return {"label": None, "prob": 0.0, "match": None, "accepted": False, "ranking": [], "reason": "no_hands"}
    seq = sequence_features(frames, loaded["meta"]["seq_len"])
    p = _probs(loaded, [seq])[0]
    prob = dict(zip(labels, map(float, p)))
    ranking = []
    for lab in labels:
        if lab.startswith("_"):
            continue
        m = verify(seq, lab, loaded)
        if m is not None:
            ranking.append((lab, m, prob.get(lab, 0.0)))
    if not ranking:
        return {"label": None, "prob": 0.0, "match": None, "accepted": False, "ranking": [], "reason": "no_templates"}
    ranking.sort(key=lambda r: r[1])
    best, match, bprob = ranking[0]
    # the runner-up must be clearly worse, otherwise it is ambiguous
    clear = len(ranking) == 1 or ranking[1][1] - match >= 0.15
    return {"label": best, "prob": bprob, "match": match, "accepted": match <= tolerance and clear,
            "ranking": ranking, "reason": "ok" if clear else "ambiguous"}
