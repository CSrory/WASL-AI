"""Shared landmark format for sentence signs (videos, live camera and avatar).

Every frame is stored as raw 2-D points in *aspect-corrected* coordinates
(x multiplied by width/height, y as-is), so a phone video and a webcam give
comparable shapes:

    {"pose": [[x, y] * 7] | None, "hands": [[[x, y] * 21], ...]}

POSE_IDX picks the upper-body points from MediaPipe Pose: nose, shoulders,
elbows, wrists. Hands are assigned to the left/right slot by distance to the
pose wrists, not by MediaPipe's handedness label, so mirrored and unmirrored
inputs behave the same.

The same Python code turns frames into model features for training and for
live recognition, so the two can never drift apart.
"""
import numpy as np

POSE_IDX = [0, 11, 12, 13, 14, 15, 16]          # nose, L/R shoulder, L/R elbow, L/R wrist
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = range(7)
N_HAND = 21
FEATURE_DIM = (7 + N_HAND * 2) * 2 + 2          # points × (x, y) + two hand-presence flags
SEQ_LEN = 32                                    # every sign is resampled to this many frames

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def _arr(points):
    return None if points is None else np.asarray(points, dtype=np.float32).reshape(-1, 2)


def assign_hands(pose, hands):
    """Return (left, right) hand arrays (or None) using distance to the pose wrists."""
    hands = [h for h in (_arr(h) for h in (hands or [])) if h is not None and len(h) == N_HAND]
    if not hands:
        return None, None
    pose = _arr(pose)
    if pose is None or len(pose) != 7:
        # no body: put a single hand on the right slot, two hands by x order
        hands = sorted(hands, key=lambda h: h[0, 0])
        return (hands[0], hands[1]) if len(hands) > 1 else (None, hands[0])
    lw, rw = pose[L_WR], pose[R_WR]
    if len(hands) == 1:
        h = hands[0]
        return (h, None) if np.linalg.norm(h[0] - lw) < np.linalg.norm(h[0] - rw) else (None, h)
    a, b = hands[0], hands[1]
    keep = np.linalg.norm(a[0] - lw) + np.linalg.norm(b[0] - rw)
    swap = np.linalg.norm(b[0] - lw) + np.linalg.norm(a[0] - rw)
    return (a, b) if keep <= swap else (b, a)


def frame_has_hands(frame) -> bool:
    return bool(frame and frame.get("hands"))


def frame_features(frame, ref=None):
    """One frame → FEATURE_DIM vector, centred on the shoulders and scaled by shoulder width.

    `ref` = (centre, scale) of the sequence; passing it keeps the body steady when a
    frame has no pose.
    """
    pose = _arr(frame.get("pose")) if frame else None
    left, right = assign_hands(frame.get("pose") if frame else None, frame.get("hands") if frame else None)
    if pose is not None and len(pose) == 7:
        centre = (pose[L_SH] + pose[R_SH]) / 2
        scale = float(np.linalg.norm(pose[L_SH] - pose[R_SH])) or 1.0
    elif ref is not None:
        centre, scale = ref
    else:
        centre, scale = np.zeros(2, np.float32), 1.0
    out = np.zeros(FEATURE_DIM, np.float32)
    parts = [(pose, 7, 0), (left, N_HAND, 14), (right, N_HAND, 14 + 42)]
    for pts, n, start in parts:
        if pts is not None and len(pts) == n:
            out[start:start + n * 2] = ((pts - centre) / scale).reshape(-1)
    out[-2] = left is not None
    out[-1] = right is not None
    return out


def sequence_reference(frames):
    """Average shoulder centre/scale over the frames that have a body."""
    cs = []
    for f in frames:
        p = _arr(f.get("pose")) if f else None
        if p is not None and len(p) == 7:
            cs.append(((p[L_SH] + p[R_SH]) / 2, float(np.linalg.norm(p[L_SH] - p[R_SH])) or 1.0))
    if not cs:
        return None
    return np.mean([c for c, _ in cs], axis=0), float(np.mean([s for _, s in cs]))


def trim_to_hands(frames, pad=2):
    """Drop the still frames before the first and after the last frame with a visible hand."""
    idx = [i for i, f in enumerate(frames) if frame_has_hands(f)]
    if not idx:
        return frames
    return frames[max(0, idx[0] - pad): idx[-1] + 1 + pad]


def resample(seq, length=SEQ_LEN):
    seq = np.asarray(seq, np.float32)
    if len(seq) == 0:
        return np.zeros((length, FEATURE_DIM), np.float32)
    pos = np.linspace(0, len(seq) - 1, length)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(seq) - 1)
    w = (pos - lo)[:, None]
    return (seq[lo] * (1 - w) + seq[hi] * w).astype(np.float32)


def sequence_features(frames, length=SEQ_LEN):
    """List of raw frames → (length, FEATURE_DIM) array ready for the sentence model."""
    frames = trim_to_hands([f for f in frames if f is not None])
    ref = sequence_reference(frames)
    return resample([frame_features(f, ref) for f in frames], length)


def mirror_frames(frames):
    """Left-right mirror of raw frames (for signers using the other hand)."""
    def m(p):
        if p is None:
            return None
        a = np.asarray(p, np.float32).copy()
        a[:, 0] = 1.0 - a[:, 0]
        return a.tolist()
    out = []
    for f in frames:
        pose = m(f.get("pose")) if f else None
        if pose is not None:
            pose = [pose[0], pose[2], pose[1], pose[4], pose[3], pose[6], pose[5]]
        out.append({"pose": pose, "hands": [m(h) for h in (f.get("hands") or [])] if f else []})
    return out
