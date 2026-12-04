"""Train the patient-sentence recogniser on landmarks extracted by extract_sentences.py.

What makes it strict:
- Positives: augmented copies of each patient clip (rotation, size, position,
  speed 0.55–1.6×, jitter, dropped frames, partial start/end, mirrored hands).
- Negatives ("_other"): the real pharmacist/idle clips plus generated foreign
  movements: random hand paths, still hands, reversed or shuffled signs,
  fragments of signs, two half-signs glued together.
- DTW thresholds per sentence, calibrated so augmented copies pass and
  foreign movements fail. The app requires classifier AND DTW to agree.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from app.landmarks import FEATURE_DIM, SEQ_LEN, frame_has_hands, mirror_frames, sequence_features, trim_to_hands
from app.sentence_model import META_PATH, MODEL_PATH, TEMPLATE_PATH, SentenceNet, nearest_template

ROOT = Path(__file__).resolve().parent
LM_DIR = ROOT / "data" / "landmarks"
OTHER = "_other"


CLIP_FPS = {}   # id(frames) -> fps, for sign durations


def load_clips():
    clips = {}
    for d in sorted(p for p in LM_DIR.iterdir() if p.is_dir()) if LM_DIR.exists() else []:
        items = []
        for f in sorted(d.glob("*.json")):
            data = json.loads(f.read_text(encoding="utf-8"))
            frames = data["frames"]
            if d.name.startswith("_") or sum(frame_has_hands(fr) for fr in frames) >= 3:
                items.append(frames)
                CLIP_FPS[id(frames)] = float(data.get("fps") or 30.0)
        if items:
            name = d.name if d.name.startswith("_") else d.name.replace("_", " ").strip()
            clips[name] = items
    return clips


# ---------------------------------------------------------------- positives
def transform(frames, rng, speed=(0.55, 1.6), crop=0.12, mirror_p=0.25):
    ang = np.deg2rad(rng.uniform(-14, 14))
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32)
    scale = rng.uniform(0.8, 1.2)
    shift = rng.uniform(-0.06, 0.06, size=2).astype(np.float32)
    jitter = rng.uniform(0.0, 0.012)
    mirror = rng.random() < mirror_p
    n = len(frames)
    start = int(rng.uniform(0, crop) * n)
    end = n - int(rng.uniform(0, crop) * n)
    picked = frames[start:max(start + 2, end)]
    keep = max(2, int(len(picked) / rng.uniform(*speed)))
    idx = np.linspace(0, len(picked) - 1, keep).round().astype(int)

    def tf(pts):
        if pts is None:
            return None
        a = np.asarray(pts, np.float32)
        if mirror:
            a = a.copy(); a[:, 0] = 1.0 - a[:, 0]
        a = (a - 0.5) @ rot.T * scale + 0.5 + shift
        return (a + rng.normal(0, jitter, a.shape)).tolist()

    out = []
    for i in idx:
        f = picked[i]
        pose = tf(f.get("pose"))
        if mirror and pose is not None:
            pose = [pose[0], pose[2], pose[1], pose[4], pose[3], pose[6], pose[5]]
        hands = [] if rng.random() < 0.05 else [tf(h) for h in f.get("hands") or []]
        out.append({"pose": pose, "hands": hands})
    # idle frames before/after, like the live window often contains
    if rng.random() < 0.5:
        pad = {"pose": out[0]["pose"], "hands": []}
        out = [pad] * int(rng.integers(0, 6)) + out + [pad] * int(rng.integers(0, 6))
    return out


# ---------------------------------------------------------------- negatives
def random_motion(pool, rng):
    """A real hand shape moved along a random smooth path for 1–4.5 s."""
    base = pool[rng.integers(len(pool))]
    pose = np.asarray(base["pose"], np.float32) if base.get("pose") else None
    hand = np.asarray(base["hands"][0], np.float32)
    n = int(rng.uniform(16, 72))
    t = np.linspace(0, 1, n)[:, None]
    k = rng.uniform(0.5, 3.0)
    path = np.hstack([np.sin(2 * np.pi * k * t + rng.uniform(0, 6)), np.cos(2 * np.pi * rng.uniform(0.3, 2.5) * t + rng.uniform(0, 6))])
    path = path * rng.uniform(0.02, 0.15, size=2) + rng.normal(0, 0.003, (n, 2))
    origin = (pose[rng.integers(1, 7)] if pose is not None else hand[0]) + rng.uniform(-0.12, 0.12, 2)
    frames = []
    for i in range(n):
        h = hand - hand[0] + origin + path[i]
        hands = [h.tolist()]
        if rng.random() < 0.3 and len(base["hands"]) > 1:
            hands.append((np.asarray(base["hands"][1]) + path[i] * 0.5).tolist())
        frames.append({"pose": pose.tolist() if pose is not None else None, "hands": hands})
    return frames


def still_hands(pool, rng):
    f = pool[rng.integers(len(pool))]
    n = int(rng.uniform(16, 72))
    return [{"pose": f.get("pose"), "hands": [(np.asarray(h) + rng.normal(0, 0.004, (21, 2))).tolist() for h in f["hands"]]}
            for _ in range(n)]


def make_negatives(pos_clips, real_other, rng, count):
    pool = [f for clips in pos_clips.values() for c in clips for f in c if frame_has_hands(f)]
    pool += [f for c in real_other for f in c if frame_has_hands(f)]
    signs = [trim_to_hands(c) for clips in pos_clips.values() for c in clips]
    negs = []
    for c in real_other:                                         # real foreign clips, augmented
        for _ in range(max(1, count // (4 * max(1, len(real_other))))):
            negs.append(transform(c, rng, crop=0.3))
    gens = ["motion", "still", "reverse", "shuffle", "fragment", "glue"]
    while len(negs) < count:
        g = gens[int(rng.integers(len(gens)))]
        if g == "motion":
            negs.append(random_motion(pool, rng))
        elif g == "still":
            negs.append(still_hands(pool, rng))
        elif g == "reverse":
            negs.append(transform(signs[rng.integers(len(signs))][::-1], rng))
        elif g == "shuffle":
            s = signs[rng.integers(len(signs))]
            blocks = [s[i:i + 4] for i in range(0, len(s), 4)]
            rng.shuffle(blocks)
            negs.append(transform([f for b in blocks for f in b], rng))
        elif g == "fragment":
            s = signs[rng.integers(len(signs))]
            a = int(rng.uniform(0, 0.6) * len(s))
            negs.append(transform(s[a:a + max(4, int(len(s) * rng.uniform(0.15, 0.35)))], rng, crop=0))
        else:
            if len(signs) > 1:
                i, j = rng.choice(len(signs), 2, replace=False)
                a, b = signs[i], signs[j]
                negs.append(transform(a[: len(a) // 2] + b[len(b) // 2:], rng))
    return negs


# ---------------------------------------------------------------- training
def feats(frame_lists):
    return np.stack([sequence_features(f) for f in frame_lists]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--copies", type=int, default=300, help="augmented copies per patient clip")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    torch.manual_seed(0); random.seed(0)

    clips = load_clips()
    pos_clips = {l: c for l, c in clips.items() if not l.startswith("_")}
    real_other = [clip for lab, cs in clips.items() if lab.startswith("_") for clip in cs]
    if not pos_clips:
        raise SystemExit("No patient sentences found. Run extract_sentences.py first.")
    labels = sorted(pos_clips) + [OTHER]
    print("Patient sentences:", {l: len(c) for l, c in pos_clips.items()}, "| real other clips:", len(real_other))

    # positives / negatives
    pos_x, pos_y = [], []
    for li, lab in enumerate(labels[:-1]):
        for c in pos_clips[lab]:
            pos_x.append(c); pos_y.append(li)
            for _ in range(args.copies):
                pos_x.append(transform(c, rng)); pos_y.append(li)
    n_neg = int(len(pos_x) * 1.3)
    neg_x = make_negatives(pos_clips, real_other, rng, n_neg)
    print(f"positives={len(pos_x)} negatives={len(neg_x)} (generated foreign movements + real other clips)")

    X = feats(pos_x + neg_x)
    Y = np.array(pos_y + [len(labels) - 1] * len(neg_x))
    perm = rng.permutation(len(Y))
    n_val = len(Y) // 6
    vi, ti = perm[:n_val], perm[n_val:]
    x, y = torch.tensor(X[ti]), torch.tensor(Y[ti])
    vx, vy = torch.tensor(X[vi]), torch.tensor(Y[vi])

    counts = np.bincount(Y[ti], minlength=len(labels)).astype(np.float32)
    weights = torch.tensor(counts.sum() / (len(labels) * np.maximum(counts, 1)))
    model = SentenceNet(len(labels))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    best, best_state = -1.0, None
    for ep in range(args.epochs):
        model.train()
        order = torch.randperm(len(y))
        for i in range(0, len(y), 128):
            b = order[i:i + 128]
            opt.zero_grad(); loss = loss_fn(model(x[b] + torch.randn_like(x[b]) * 0.01), y[b]); loss.backward(); opt.step()
        model.eval()
        with torch.inference_mode():
            pred = model(vx).argmax(1)
        acc = (pred == vy).float().mean().item()
        false_pos = ((pred != len(labels) - 1) & (vy == len(labels) - 1)).float().sum().item() / max(1, (vy == len(labels) - 1).sum().item())
        if acc >= best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
        if (ep + 1) % 5 == 0:
            print(f"epoch {ep + 1}/{args.epochs}  loss={loss.item():.3f}  check_acc={acc:.3f}  foreign_accepted={false_pos:.3f}")

    # ---- DTW templates and thresholds
    print("Calibrating DTW thresholds…")
    templates, thresholds, stats = {}, {}, {}
    cal_neg = neg_x[: min(len(neg_x), 500)]
    neg_feats = feats(cal_neg)
    for lab in labels[:-1]:
        temps = [sequence_features(c) for c in pos_clips[lab]] + [sequence_features(mirror_frames(c)) for c in pos_clips[lab]]
        templates[lab] = temps
        pos_cal = feats([transform(c, rng) for c in pos_clips[lab] for _ in range(max(1, 120 // len(pos_clips[lab])))])
        other_pos = feats([transform(c, rng) for l2, cs in pos_clips.items() if l2 != lab for c in cs for _ in range(40)]) \
            if len(pos_clips) > 1 else np.zeros((0, SEQ_LEN, FEATURE_DIM), np.float32)
        d_pos = np.array([nearest_template(s, temps) for s in pos_cal])
        d_neg = np.array([nearest_template(s, temps) for s in np.concatenate([neg_feats, other_pos])])
        p95, n03 = float(np.percentile(d_pos, 95)), float(np.percentile(d_neg, 3))
        thr = (p95 + n03) / 2 if p95 < n03 else p95
        thresholds[lab] = thr
        stats[lab] = {"pos_p95": p95, "neg_p03": n03, "pos_pass": float((d_pos <= thr).mean()), "neg_pass": float((d_neg <= thr).mean())}
        print(f"  {lab}: threshold={thr:.3f}  copies accepted={stats[lab]['pos_pass']:.0%}  foreign accepted={stats[lab]['neg_pass']:.1%}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, MODEL_PATH)
    np.savez(TEMPLATE_PATH, **{f"{lab}__{i}": t for lab, ts in templates.items() for i, t in enumerate(ts)})
    META_PATH.write_text(json.dumps({
        "labels": labels, "seq_len": SEQ_LEN, "feature_dim": FEATURE_DIM, "check_acc": best,
        "honest_check": False, "clips": {l: len(c) for l, c in pos_clips.items()},
        "dtw_threshold": thresholds, "dtw_stats": stats,
        "durations": {lab: float(np.mean([len(trim_to_hands(c)) / CLIP_FPS.get(id(c), 30.0) for c in cs])) for lab, cs in pos_clips.items()},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved. Classifier check accuracy {best:.1%} (augmented copies — optimistic with one clip per sentence).")


if __name__ == "__main__":
    main()
