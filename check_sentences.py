"""Check the sentence recogniser: each clip played as if recorded with «ابدأ الإشارة»."""
import json
from pathlib import Path

from app.sentence_model import LIVE_FPS, load_sentence_model, recognize_segment

ROOT = Path(__file__).resolve().parent
loaded = load_sentence_model()
if loaded is None:
    raise SystemExit("No sentence model. Train it first.")
print("tolerance used by the app: صارم 0.8 · عادي 1.3 · مرن 1.7 (match must be ≤ tolerance)\n")
files = sorted((ROOT / "data" / "landmarks").glob("*/*.json")) + sorted((ROOT / "logs" / "segments").glob("*.json"))
for f in files:
    fr = json.loads(f.read_text(encoding="utf-8"))
    frames = fr["frames"]
    step = (fr.get("fps") or 30) / LIVE_FPS
    clip = [frames[int(i * step)] for i in range(int(len(frames) / step))]
    r = recognize_segment(clip, loaded, tolerance=1.3)
    rk = "  ".join(f"{l}={m:.2f}" for l, m, _ in r["ranking"])
    print(f"{f.parent.name}/{f.stem}: best={r['label']} match={r['match'] if r['match'] is None else round(r['match'], 2)} "
          f"accepted@عادي={r['accepted']} ({r['reason']})  | {rk}")
