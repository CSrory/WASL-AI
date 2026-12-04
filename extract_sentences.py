"""Extract hand and upper-body landmarks from the videos.

Two separate inputs, never mixed:

    data/sentences/<patient sentence>/*.mp4    → recogniser training data
    data/sentences/_other/*.mp4                → "not a patient sentence" examples
    data/avatar_videos/<pharmacist sentence>/*.mp4 → avatar motion only

Output:
    data/landmarks/<sentence>/<clip>.json   landmarks per frame (training data)
    data/avatar/<sentence>.json             the motion the avatar replays

The avatar uses the clip whose name starts with "avatar" if there is one,
otherwise the first clip. Only recorded motion is ever replayed.
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp

from app.landmarks import POSE_IDX, frame_has_hands, trim_to_hands

ROOT = Path(__file__).resolve().parent
VIDEO_DIR = ROOT / "data" / "sentences"
AVATAR_VIDEO_DIR = ROOT / "data" / "avatar_videos"
OUT_DIR = ROOT / "data" / "landmarks"
AVATAR_DIR = ROOT / "data" / "avatar"
MP_DIR = ROOT / "models" / "mediapipe"
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
MODELS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
}


def ensure_models():
    MP_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in MODELS.items():
        path = MP_DIR / name
        if not path.exists():
            print(f"Downloading {name} …")
            urllib.request.urlretrieve(url, path)
    return MP_DIR / "hand_landmarker.task", MP_DIR / "pose_landmarker_lite.task"


def make_landmarkers():
    hand_path, pose_path = ensure_models()
    v = mp.tasks.vision
    base = mp.tasks.BaseOptions
    hands = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
        base_options=base(model_asset_path=str(hand_path)), running_mode=v.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.4, min_tracking_confidence=0.4))
    pose = v.PoseLandmarker.create_from_options(v.PoseLandmarkerOptions(
        base_options=base(model_asset_path=str(pose_path)), running_mode=v.RunningMode.VIDEO))
    return hands, pose


def video_frames(path: Path, max_side=640):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not cap.isOpened():
        raise RuntimeError("cannot open video")
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        if max(h, w) > max_side:
            s = max_side / max(h, w)
            bgr = cv2.resize(bgr, (int(w * s), int(h * s)))
        yield i, fps, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()


def extract(path: Path, hands_lm, pose_lm):
    frames, fps, ts = [], 30.0, 0
    for i, fps, rgb in video_frames(path):
        h, w = rgb.shape[:2]
        aspect = w / h
        ts = int(i * 1000 / fps) + 1
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        hr = hands_lm.detect_for_video(image, ts)
        pr = pose_lm.detect_for_video(image, ts)
        pose = None
        if pr.pose_landmarks:
            lm = pr.pose_landmarks[0]
            pose = [[round(lm[k].x * aspect, 4), round(lm[k].y, 4)] for k in POSE_IDX]
        hands = [[[round(p.x * aspect, 4), round(p.y, 4)] for p in hand] for hand in (hr.hand_landmarks or [])]
        frames.append({"pose": pose, "hands": hands})
    return {"fps": fps, "frames": frames}


def extract_clip(clip, label):
    """Run both landmarkers on one clip (fresh landmarkers: VIDEO mode needs increasing timestamps)."""
    hands_lm, pose_lm = make_landmarkers()
    try:
        data = extract(clip, hands_lm, pose_lm)
    finally:
        hands_lm.close(); pose_lm.close()
    data["label"] = label
    data["source"] = clip.name
    return data


def videos_in(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-extract clips that were already processed")
    args = ap.parse_args()
    found = False

    # 1) recogniser training data (patient sentences + _other)
    if VIDEO_DIR.exists():
        for sent_dir in sorted(p for p in VIDEO_DIR.iterdir() if p.is_dir()):
            label = sent_dir.name.replace("_", " ").strip() if not sent_dir.name.startswith("_") else sent_dir.name
            out = OUT_DIR / sent_dir.name
            out.mkdir(parents=True, exist_ok=True)
            for clip in videos_in(sent_dir):
                found = True
                target = out / (clip.stem + ".json")
                if target.exists() and not args.force:
                    data = json.loads(target.read_text(encoding="utf-8"))
                else:
                    try:
                        data = extract_clip(clip, label)
                    except Exception as exc:
                        print(f"[{label}] {clip.name}: failed ({exc})")
                        continue
                    target.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                with_hands = sum(frame_has_hands(f) for f in data["frames"])
                print(f"[train · {label}] {clip.name}: {len(data['frames'])} frames, hands visible in {with_hands}")
                if with_hands == 0:
                    print("   ⚠ no hands detected — this clip will be ignored")

    # 2) avatar motion (pharmacist sentences only)
    if AVATAR_VIDEO_DIR.exists():
        AVATAR_DIR.mkdir(parents=True, exist_ok=True)
        for sent_dir in sorted(p for p in AVATAR_VIDEO_DIR.iterdir() if p.is_dir()):
            clips = videos_in(sent_dir)
            if not clips:
                continue
            found = True
            label = sent_dir.name.replace("_", " ").strip()
            target = AVATAR_DIR / (sent_dir.name + ".json")
            if target.exists() and not args.force:
                print(f"[avatar · {label}] already extracted")
                continue
            clip = next((c for c in clips if c.stem.lower().startswith("avatar")), clips[0])
            try:
                data = extract_clip(clip, label)
            except Exception as exc:
                print(f"[avatar · {label}] {clip.name}: failed ({exc})")
                continue
            with_hands = sum(frame_has_hands(f) for f in data["frames"])
            if not with_hands:
                print(f"[avatar · {label}] ⚠ no hands detected in {clip.name}; skipped")
                continue
            avatar = {"label": label, "fps": data["fps"], "source": clip.name,
                      "frames": trim_to_hands(data["frames"], pad=4)}
            target.write_text(json.dumps(avatar, ensure_ascii=False), encoding="utf-8")
            print(f"[avatar · {label}] {len(avatar['frames'])} frames saved from {clip.name}")

    if not found:
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        AVATAR_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        print(f"No videos found in {VIDEO_DIR} or {AVATAR_VIDEO_DIR}")
        sys.exit(1)
    print("Done. Next: python train_sentences.py")


if __name__ == "__main__":
    main()
