import json
import os
import subprocess
import sys
import time
from datetime import datetime
from html import escape
from io import BytesIO
from pathlib import Path

# يسمح بالتشغيل بـ `streamlit run app/main.py` من أي مكان
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# إعادة تحميل وحدات التطبيق التي تغيّرت على القرص (مراقب Streamlit لا يلتقطها لأن .venv داخل app)
_first = "_wasl_mtimes" not in sys.modules
_mtimes = sys.modules.setdefault("_wasl_mtimes", type(sys)("_wasl_mtimes")).__dict__
for _name in [n for n in list(sys.modules) if n.startswith("app.") and n != "app.main"]:
    _file = getattr(sys.modules[_name], "__file__", None)
    if _file and Path(_file).exists():
        _m = Path(_file).stat().st_mtime
        if _first or _mtimes.get(_name, _m) != _m:
            del sys.modules[_name]
            _mtimes.pop(_name, None)
for _f in (ROOT / "app").glob("*.py"):
    _mtimes.setdefault("app." + _f.stem, _f.stat().st_mtime)

import streamlit as st

from app.avatar import AVATAR_DIR, avatar_clips, split_by_sentences
from app.components import (avatar_player, camera, decode_frame, file_to_data_url, image_to_data_url,
                            sentence_camera, sign_player, speak_button)
from app.data_access import dataset_labels, first_sample, get_dataset, image_for_letter
from app.labels import HF_NAMES, LABELS
from app.model import MODEL_PATH, load_model, predict
from app.sentence_model import META_PATH, MODEL_PATH as SENT_MODEL_PATH, TEMPLATE_PATH, load_sentence_model, recognize_segment
from app.spelling import analyze
from app.word_dictionary import WORD_DIR, dictionary_size, word_sign

LETTER_THRESHOLD = 0.80     # أقل ثقة لقبول الحرف
STABLE_FRAMES = 3           # عدد الإطارات المتتالية بنفس الحرف قبل إضافته
SENTENCE_THRESHOLD = 0.85   # أقل ثقة لقبول الجملة
VIDEO_DIR = ROOT / "data" / "sentences"
AVATAR_VIDEO_DIR = ROOT / "data" / "avatar_videos"
LOG_DIR = ROOT / "logs"

st.set_page_config(page_title="وَصْل | المريض والصيدلي", page_icon=str(ROOT / "app" / "assets" / "logo.png"), layout="wide")
st.markdown("""
<style>
/* هوية وَصْل: الكريمي 40% خلفيات · الزمردي 30% شعار وأزرار · النعناعي 20% بطاقات · الطيني 10% تفاصيل */
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');
:root{--cream:#FFF8E7;--emerald:#065F46;--emerald-2:#0B7A5B;--mint:#A7F3D0;--mint-soft:#E3FBF0;--clay:#D97757;--ink:#16302A;--muted:#5E7069;--card:#FFFFFF;--line:#EADFC8}
html, body, [class*='css'], .stMarkdown, .stButton button, input, textarea, label, p, span, div {font-family:'IBM Plex Sans Arabic',Tahoma,sans-serif !important;}
/* أيقونات Streamlit (أسهم القوائم وغيرها) تحتاج خطها الخاص */
[data-testid="stIconMaterial"], [data-testid="stIconMaterial"] * {font-family:'Material Symbols Rounded' !important; direction:ltr}
.stApp {direction:rtl; background:var(--cream)}
.stApp, .stApp p, .stApp label, .stApp span, .stApp li, [data-testid="stWidgetLabel"] p, .stRadio p {color:var(--ink)}
[data-testid="stHeader"] {display:none} [data-testid="stToolbar"] {display:none}
.block-container {max-width:1180px; padding-top:1rem}
/* header */
.hero {display:flex; align-items:center; gap:14px; background:var(--card); border-radius:28px; padding:10px 18px; margin-bottom:10px;
       box-shadow:0 6px 24px rgba(6,95,70,.08)}
.hero img {width:52px; height:52px} .hero img.title {width:auto; height:40px; display:block; margin-bottom:2px}
.hero h1 {font-size:1.7rem; margin:0; padding:0; color:var(--emerald) !important; font-weight:700}
.hero p {margin:0; font-size:.95rem; color:var(--muted) !important}
.hero .pill {margin-inline-start:auto; background:var(--mint); color:var(--emerald) !important; border-radius:999px; padding:4px 14px; font-size:.85rem; font-weight:600}
/* tabs as a pill switch */
[role="tablist"] {background:var(--card); border-radius:999px; padding:6px; gap:6px; box-shadow:0 4px 18px rgba(6,95,70,.07); width:fit-content; border:none !important}
[role="tablist"]::before, [role="tablist"]::after {display:none !important}
[data-testid="stTab"] {border-radius:999px !important; padding:8px 24px !important; border:none !important; box-shadow:none !important}
[data-testid="stTab"] p {font-size:1.05rem !important; font-weight:600 !important; color:var(--muted) !important}
[data-testid="stTab"][aria-selected="true"] {background:var(--emerald) !important}
[data-testid="stTab"][aria-selected="true"] p {color:#fff !important}
[data-testid="stTabs"] > div:first-child, [data-testid="stTabs"] [role="tablist"] + div {border:none !important}
/* cards */
.card {background:var(--card); border:none; border-radius:24px; padding:16px 20px; margin:8px 0; box-shadow:0 6px 24px rgba(6,95,70,.07)}
.big {font-size:1.45rem; font-weight:600}
.letter {font-size:4.2rem; font-weight:700; line-height:1; text-align:center; color:var(--emerald) !important}
.sentence {font-size:2.1rem; font-weight:700; line-height:1.25; text-align:center; color:var(--emerald) !important}
.draft {background:var(--mint-soft); border-radius:20px; padding:14px 18px; font-size:1.5rem; min-height:64px; border:2px dashed var(--mint)}
.note {background:#FFF1E8; border-radius:16px; padding:10px 14px} .note, .note * {color:#8A4A31 !important}
.bad {background:#FDECE6; border-radius:16px; padding:10px 14px; border-inline-start:4px solid var(--clay)} .bad, .bad * {color:#7A3420 !important}
.ok {background:var(--mint-soft); border-radius:16px; padding:10px 14px; border-inline-start:4px solid var(--emerald)} .ok, .ok * {color:var(--emerald) !important}
.chips {display:flex; flex-wrap:wrap; gap:6px; margin:6px 0}
.chip {padding:5px 12px; border-radius:999px; font-size:0.95rem; border:1px solid transparent}
.chip.sentence {background:var(--emerald); color:#fff !important; font-weight:600; font-size:.95rem; line-height:1.4; text-align:start}
.chip.word {background:var(--mint)} .chip.spelled {background:var(--mint-soft); border-color:var(--mint)}
.chip.partial {background:#FFF1E8; border-color:var(--clay)} .chip.none {background:#FDECE6; border-color:var(--clay); text-decoration:line-through}
.avatar-off {display:flex; gap:14px; align-items:center; background:var(--mint-soft); border-radius:24px; padding:12px 16px; margin-top:10px}
.avatar-off .head {flex:none; width:54px; height:54px; border:3px dashed var(--emerald); border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:22px; color:var(--emerald)}
.log-item {background:var(--card); border-radius:16px; padding:8px 14px; margin:6px 0; box-shadow:0 2px 10px rgba(6,95,70,.05)}
.log-item b {color:var(--emerald) !important}
/* buttons: soft pills */
.stButton button, [data-testid="stBaseButton-secondary"] {background:var(--card) !important; color:var(--ink) !important; border:1px solid var(--line) !important;
       border-radius:999px !important; min-height:46px; font-weight:500; box-shadow:0 2px 8px rgba(6,95,70,.05)}
.stButton button:hover {border-color:var(--emerald) !important; background:var(--mint-soft) !important}
.stButton button p {color:inherit !important}
[data-testid="stBaseButton-primary"], .stButton button[kind="primary"] {background:var(--emerald) !important; color:#fff !important; border-color:var(--emerald) !important; font-weight:600}
[data-testid="stBaseButton-primary"]:hover {background:var(--emerald-2) !important}
.stButton button:disabled {opacity:.45}
/* inputs */
input, textarea, [data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div {background:var(--card) !important; color:var(--ink) !important;
       font-size:1.1rem !important; border-radius:18px !important}
[data-testid="stExpander"] details {background:var(--card); border:none; border-radius:20px; box-shadow:0 4px 18px rgba(6,95,70,.06)}
/* radios and progress */
[role="radiogroup"] label div:first-child {border-color:var(--emerald) !important}
[data-testid="stProgress"] > div > div > div > div {background:var(--emerald) !important}
[data-testid="stProgress"] > div > div {background:var(--mint-soft) !important; border-radius:999px}
hr {border-color:var(--line) !important}
</style>
""", unsafe_allow_html=True)

_logo = ROOT / "app" / "assets" / "logo.png"
_logo_src = ("data:image/png;base64," + __import__("base64").b64encode(_logo.read_bytes()).decode()) if _logo.exists() else ""
_logo_html = f'<img src="{_logo_src}" alt="وصل">' if _logo_src else ""
_title = ROOT / "app" / "assets" / "title.png"
_title_html = (f'<img class="title" src="data:image/png;base64,{__import__("base64").b64encode(_title.read_bytes()).decode()}" alt="وصل">'
               if _title.exists() else "<h1>وصل</h1>")
st.markdown("<div class='hero'>" + _logo_html +
            "<div>" + _title_html + "<p>يدٌ تمتد بين المريض والصيدلي، بلغة الإشارة</p></div>"
            "<span class='pill'>صيدلية</span></div>", unsafe_allow_html=True)
st.caption("يتعرّف على حروف ArASL وعلى الجمل المدرّبة من فيديوهاتكم فقط؛ الـAvatar يعيد حركة فيديو مسجّل، ولا تُعرض إشارة غير موجودة في البيانات.")

# ---------- الحالة المشتركة ----------
ss = st.session_state
for k, v in {"draft": "", "inbox": None, "reply": None, "log": [], "hist": [], "last_added": None,
             "current": None, "sent_current": None, "auto_add": True, "jobs": {},
             "seg_state": {"seg": None, "accepted": [], "pending": None, "last": 0.0}, "strictness": "عادي"}.items():
    ss.setdefault(k, v)


def now():
    return datetime.now().strftime("%H:%M")


@st.cache_resource(show_spinner=False)
def _cached_letter_model(mtime):
    return load_model()


@st.cache_resource(show_spinner=False)
def _cached_sentence_model(mtime):
    return load_sentence_model()


def get_model():
    return _cached_letter_model(MODEL_PATH.stat().st_mtime) if MODEL_PATH.exists() else None


def get_sentence_model():
    if not (SENT_MODEL_PATH.exists() and META_PATH.exists()):
        return None
    tm = TEMPLATE_PATH.stat().st_mtime if TEMPLATE_PATH.exists() else 0
    return _cached_sentence_model(SENT_MODEL_PATH.stat().st_mtime + META_PATH.stat().st_mtime + tm)


def labels():
    try:
        return dataset_labels()
    except Exception:
        return LABELS


def ds_ready():
    try:
        with st.spinner("تحميل قاعدة صور ArASL…"):
            get_dataset()
        return True
    except Exception as exc:
        st.error(f"تعذّر تحميل قاعدة صور ArASL: {exc}")
        return False


def gtts_button(text, key):
    if st.button("صوت عبر الإنترنت (gTTS)", key=key):
        try:
            from gtts import gTTS
            buf = BytesIO()
            gTTS(text=text, lang="ar").write_to_fp(buf)
            st.audio(buf.getvalue(), format="audio/mp3", autoplay=True)
        except Exception as exc:
            st.error(f"تعذّر إنشاء الصوت (يحتاج إنترنت): {exc}")


def reply_plan(text):
    """[("sentence", clip) | ("text", analysis)] — what can be shown from the data, and how."""
    plan = []
    for kind, part in split_by_sentences(text):
        plan.append((kind, part if kind == "sentence" else analyze(part, word_sign)))
    return plan


def chips(plan):
    names = {"word": "إشارة كلمة", "spelled": "تهجئة", "partial": "تهجئة ناقصة", "none": "غير مدعومة"}
    html = []
    for kind, part in plan:
        if kind == "sentence":
            html.append(f"<span class='chip sentence' title='جملة مسجّلة (Avatar)'>{escape(part['label'])}</span>")
        else:
            html += [f"<span class='chip {a['kind']}' title='{names[a['kind']]}'>{escape(a['word'])}</span>" for a in part]
    return f"<div class='chips'>{''.join(html)}</div>"


def unsupported_notes(plan):
    lines = []
    for kind, part in plan:
        if kind != "text":
            continue
        for a in part:
            if a["kind"] == "none":
                lines.append(f"«{escape(a['word'])}»: لا توجد لها إشارة في البيانات، ولن تُعرض.")
            elif a["kind"] == "partial":
                miss = "، ".join(dict.fromkeys(a["missing"]))
                lines.append(f"«{escape(a['word'])}»: الحروف ({escape(miss)}) غير موجودة في ArASL؛ تُعرض بقية الحروف فقط.")
    return lines


def send_reply():
    text = ss.get("reply_text", "").strip()
    if not text:
        return
    ss.reply = {"text": text, "time": now()}
    ss.log.append((now(), "الصيدلي", text))
    ss.reply_text = ""


def send_draft():
    text = ss.draft.strip()
    if not text:
        return
    ss.inbox = {"text": text, "time": now()}
    ss.log.append((now(), "المريض", text))
    ss.draft, ss.hist, ss.last_added = "", [], None


def add_to_draft(text, joiner=""):
    ss.draft = (ss.draft.rstrip() + joiner + text) if (joiner and ss.draft.strip()) else ss.draft + text


def draft_box(sentences=None):
    st.markdown("**النص الذي سيصل للصيدلي**")
    empty_hint = "<span style='color:#8a9a9b;font-size:1rem'>يظهر هنا ما يتعرّف عليه البرنامج</span>"
    st.markdown(f"<div class='draft'>{escape(ss.draft) or empty_hint}</div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c3 = st
    c1.button("حذف حرف", width="stretch", key=f"del_{st.session_state.get('_mode', '')}",
              on_click=lambda: ss.update(draft=ss.draft[:-1]))
    c2.button("مسح", width="stretch", key=f"clr_{st.session_state.get('_mode', '')}",
              on_click=lambda: ss.update(draft="", hist=[], last_added=None))
    if c3.button("إرسال للصيدلي ←", type="primary", width="stretch", disabled=not ss.draft.strip(),
                 key=f"send_{st.session_state.get('_mode', '')}"):
        send_draft()
        st.rerun()  # تحديث واجهة الصيدلي أيضًا
    if sentences:
        st.caption("أو اختاري الجملة يدويًا إذا ما التقطتها الكاميرا:")
        for lab in sentences:
            st.button(lab, key=f"pick_{lab}", width="stretch", on_click=add_to_draft, args=(lab, "، "))


# ---------- مهام الخلفية (تدريب/استخراج) ----------
JOBS = {
    "install": ("تثبيت MediaPipe", ["-m", "pip", "install", "--retries", "15", "--timeout", "60", "mediapipe>=0.10.14", "opencv-contrib-python>=4.8"]),
    "letters": ("تدريب نموذج الحروف", ["train.py", "--epochs", "8"]),
    "extract": ("استخراج النقاط من الفيديوهات", ["extract_sentences.py"]),
    "sentences": ("تدريب نموذج الجمل", ["train_sentences.py"]),
    "check": ("فحص نموذج الجمل", ["check_sentences.py"]),
}


def job_running(name):
    p = ss.jobs.get(name)
    return p is not None and p.poll() is None


def start_job(name):
    LOG_DIR.mkdir(exist_ok=True)
    log = open(LOG_DIR / f"{name}.log", "w", encoding="utf-8")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    cmd = JOBS[name][1]
    cmd = cmd if cmd[0].startswith("-") else [str(ROOT / cmd[0]), *cmd[1:]]
    ss.jobs[name] = subprocess.Popen([sys.executable, *cmd], cwd=str(ROOT),
                                     stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=flags)


def log_tail(name, n=8):
    f = LOG_DIR / f"{name}.log"
    if name == "letters" and not f.exists():
        f = ROOT / "train_log.txt"
    if not f.exists():
        return ""
    return "\n".join(f.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])


patient_tab, pharm_tab = st.tabs(["واجهة المريض", "واجهة الصيدلي"])

# ============================== واجهة المريض ==============================
with patient_tab:


    sent_model = get_sentence_model()
    letter_model = get_model()
    modes = ["جمل مدرّبة", "حروف ArASL"]
    mode = st.radio("طريقة الإشارة", modes, horizontal=True, index=0 if sent_model else 1, key="_mode")

    if mode == "جمل مدرّبة":
        if sent_model is None:
            st.markdown("<div class='bad'>نموذج الجمل غير مدرّب بعد. ضعي الفيديوهات في <b>data\\sentences</b> "
                        "ثم من قسم «للمطوّرين» أسفل الصفحة: استخراج النقاط ← تدريب نموذج الجمل.</div>", unsafe_allow_html=True)
        else:
            st.caption("جمل المريض التي يعرفها النموذج: " + "، ".join(l for l in sent_model["meta"]["labels"] if not l.startswith("_")))

        @st.fragment
        def accept_sentence(label):
            """«اعتمد»: write the sentence and keep this sign as a training example of it."""
            add_to_draft(label, "، ")
            frames = ss.get("last_seg_frames")
            if frames:
                target = ROOT / "data" / "landmarks" / label
                target.mkdir(parents=True, exist_ok=True)
                (target / f"live_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(
                    json.dumps({"fps": 16, "label": label, "source": "camera", "frames": frames}, ensure_ascii=False),
                    encoding="utf-8")
                ss.last_seg_frames = None
            if ss.sent_current:
                ss.sent_current["added"] = True
                ss.sent_current["label"] = label
                ss.sent_current["confirmed_by_user"] = True

        def live_sentences():
            cam_col, info_col = st.columns([3, 2], gap="medium")
            with cam_col:
                seg = sentence_camera(ready=sent_model is not None)
                st.radio("الدقة", ["صارم", "عادي", "مرن"], key="strictness", horizontal=True,
                         help="صارم: يكتب الجملة تلقائيًا فقط عند تطابق قوي. مرن: يكتب حتى مع تطابق أضعف.")
            if seg and sent_model is not None and seg.get("frames") and seg.get("seg") != ss.get("last_seg_id"):
                ss.last_seg_id = seg.get("seg")
                tol = {"صارم": 0.8, "عادي": 1.3, "مرن": 1.7}.get(ss.get("strictness", "عادي"), 1.3)
                res = recognize_segment(seg["frames"], sent_model, tolerance=tol)
                ss.sent_current = res
                ss.last_seg_frames = seg["frames"]
                if res["accepted"]:
                    add_to_draft(res["label"], "، ")
                    res["added"] = True
                try:   # diagnostics, and keep the raw sign for later analysis
                    seg_dir = LOG_DIR / "segments"
                    seg_dir.mkdir(parents=True, exist_ok=True)
                    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
                    (seg_dir / f"{stamp}.json").write_text(json.dumps({"fps": 16, "frames": seg["frames"], "result": {
                        k: res[k] for k in ("label", "prob", "match", "accepted", "reason")}}, ensure_ascii=False), encoding="utf-8")
                    with open(LOG_DIR / "live.log", "a", encoding="utf-8") as lf:
                        rk = " ".join(f"{l}:{m:.2f}" for l, m, _ in res["ranking"])
                        lf.write(f"{stamp} manual frames={len(seg['frames'])} label={res['label']} match={res['match']} "
                                 f"accepted={res['accepted']} reason={res['reason']} tol={tol} ranking=[{rk}]\n")
                except Exception:
                    pass

            with info_col:
                res = ss.sent_current if isinstance(ss.get("sent_current"), dict) else None
                box = "<div class='card' style='text-align:center;padding:10px 14px'><div style='font-size:.9rem;color:#5b6b6c'>الجملة المتعرَّف عليها</div>"
                if res and res.get("label"):
                    box += f"<div class='sentence'>{escape(res['label'])}</div>"
                    if res.get("confirmed_by_user"):
                        box += "<div style='font-size:.9rem'>اعتمدتِها، وأُضيفت للنص وحُفظت كمثال تدريب</div>"
                    elif res.get("added"):
                        box += "<div style='font-size:.9rem'>تطابقت وأُضيفت للنص</div>"
                    else:
                        why = "قريبة من جملتين" if res.get("reason") == "ambiguous" else "التطابق غير كافٍ"
                        box += f"<div style='font-size:.9rem'>أقرب جملة ({why}) — اضغطي «اعتمد» إذا كانت صحيحة</div>"
                elif res and res.get("reason") == "no_hands":
                    box += "<div class='sentence'>—</div><div style='font-size:.9rem'>لم تظهر اليدان بوضوح</div>"
                else:
                    box += "<div class='sentence'>…</div><div style='font-size:.9rem'>اضغطي «ابدأ الإشارة» تحت الكاميرا</div>"
                st.markdown(box + "</div>", unsafe_allow_html=True)
                if res and res.get("ranking"):
                    tol = {"صارم": 0.8, "عادي": 1.3, "مرن": 1.7}.get(ss.get("strictness", "عادي"), 1.3)
                    for lab, m, _ in res["ranking"]:
                        c1, c2 = st.columns([3, 2])
                        c1.progress(max(0.0, min(1.0, 1.0 - m / (2 * tol))), text=f"{lab}")
                        if not res.get("added"):
                            c2.button("اعتمد", key=f"acc_{lab}_{ss.get('last_seg_id')}", width="stretch",
                                      on_click=accept_sentence, args=(lab,))
                draft_box([l for l in sent_model["meta"]["labels"] if not l.startswith("_")] if sent_model else None)

        live_sentences()

    else:
        if letter_model is None:
            st.markdown("<div class='bad'>نموذج الحروف غير مدرّب بعد. من قسم «للمطوّرين» اضغطي «تدريب نموذج الحروف».</div>",
                        unsafe_allow_html=True)

        @st.fragment
        def live_letters():
            lbls = labels()
            cam_col, info_col = st.columns([3, 2], gap="large")
            with cam_col:
                frame = camera(ready=letter_model is not None)
            if frame and letter_model is not None:
                idx, conf = predict(decode_frame(frame), letter_model)
                letter = lbls[idx] if idx < len(lbls) else None
                ss.current = (letter, conf)
                ss.hist = (ss.hist + [letter if conf >= LETTER_THRESHOLD else None])[-STABLE_FRAMES:]
                if ss.hist[-1] is None:
                    ss.last_added = None
                stable = len(ss.hist) == STABLE_FRAMES and ss.hist[0] and all(h == ss.hist[0] for h in ss.hist)
                if ss.auto_add and stable and ss.last_added != ss.hist[0]:
                    ss.draft += ss.hist[0]
                    ss.last_added, ss.hist = ss.hist[0], []
            with info_col:
                st.markdown("**الحرف المتعرَّف عليه**")
                if ss.current:
                    letter, conf = ss.current
                    st.markdown(f"<div class='letter'>{escape(letter if conf >= LETTER_THRESHOLD else '؟')}</div>", unsafe_allow_html=True)
                    st.progress(min(1.0, conf), text=f"الثقة {conf:.0%}" + ("" if conf >= LETTER_THRESHOLD else " — منخفضة، لا يُضاف"))
                    if conf >= LETTER_THRESHOLD and ds_ready():
                        ref = image_for_letter(letter)
                        if ref is not None:
                            st.image(ref, caption=f"الصورة المطابقة في ArASL: {letter}", width=150)
                else:
                    st.caption("شغّلي الكاميرا وضعي يدك داخل المربع.")
                st.toggle("إضافة الحرف تلقائيًا عند ثباته", key="auto_add")
                b1, b2 = st.columns(2)
                b1.button("أضف الحرف الحالي", width="stretch", disabled=not (ss.current and ss.current[1] >= LETTER_THRESHOLD),
                          on_click=lambda: ss.update(draft=ss.draft + ss.current[0]))
                b2.button("مسافة", width="stretch",
                          on_click=lambda: ss.update(draft=ss.draft + " ") if ss.draft and not ss.draft.endswith(" ") else None)
                draft_box()

        live_letters()

    st.divider()
    if ss.reply:
        r = ss.reply
        plan = reply_plan(r["text"])
        st.markdown("### رسالة الصيدلي")
        st.markdown(f"<div class='card big'>{escape(r['text'])}</div>", unsafe_allow_html=True)
        st.markdown(chips(plan), unsafe_allow_html=True)

        clips = [part for kind, part in plan if kind == "sentence"]
        texts = [part for kind, part in plan if kind == "text"]
        left, right = st.columns(2, gap="large") if clips and texts else (st.container(), None)
        if clips:
            with left:
                st.markdown("**Avatar** · يعيد حركة الفيديو المسجّل للجملة")
                avatar_player([{"label": c["label"], "fps": c.get("fps", 25), "frames": c["frames"]} for c in clips],
                              key=f"av_{r['time']}_{len(r['text'])}")
        if texts:
            with (right or left):
                items = []
                if any(a["signs"] for part in texts for a in part) and ds_ready():
                    wi = 0
                    for part in texts:
                        for a in part:
                            if a["kind"] == "word":
                                items.append({"src": file_to_data_url(a["file"]), "label": a["word"], "word": a["word"], "w": wi, "kind": "word"})
                            for sign in a["signs"]:
                                img = image_for_letter(sign)
                                if img is not None:
                                    items.append({"src": image_to_data_url(img), "label": sign, "word": a["word"], "w": wi, "kind": "letter"})
                            wi += 1
                if clips:
                    st.markdown("**بقية الرد** · تهجئة بصور الحروف")
                sign_player(items, key=f"player_{r['time']}_{len(r['text'])}")
        notes = unsupported_notes(plan)
        if notes:
            st.markdown("<div class='bad'><b>غير مدعوم في القاموس:</b><br>" + "<br>".join(notes) + "</div>", unsafe_allow_html=True)
        if not clips:
            st.markdown("<div class='avatar-off'><div class='head'>?</div><div><b>لا يوجد Avatar لهذا الرد</b><br>"
                        "الـAvatar متاح فقط للجمل المسجّلة: "
                        + (escape("، ".join(c["label"] for c in avatar_clips().values())) or "لا توجد جمل مسجّلة بعد")
                        + ". بقية الكلام يُعرض تهجئةً بصور الحروف.</div></div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='card'><b>رسالة الصيدلي تظهر هنا</b><br>"
                    "<span style='color:#5b6b6c'>لما يرسل الصيدلي ردًا من «واجهة الصيدلي» يظهر هنا، "
                    "والجمل المسجّلة تظهر بالـAvatar.</span></div>", unsafe_allow_html=True)

# ============================== واجهة الصيدلي ==============================
with pharm_tab:
    st.markdown("### رسالة المريض")
    if ss.inbox:
        st.markdown(f"<div class='card big'>{escape(ss.inbox['text'])}"
                    f"<div style='font-size:.85rem;color:#5b6b6c'>{escape(ss.inbox['time'])} · من التعرّف على الإشارة</div></div>",
                    unsafe_allow_html=True)
        a, b = st.columns(2)
        with a:
            speak_button(ss.inbox["text"], key=f"speak_{ss.inbox['time']}")
        with b:
            gtts_button(ss.inbox["text"], key="gtts_inbox")
        st.caption("النص ناتج عن نموذج تعرّف وقد يخطئ. تأكّد من المريض عند الشك.")
    else:
        st.markdown("<div class='card' style='color:#5E7069'>لم تصل رسالة من المريض بعد.</div>", unsafe_allow_html=True)

    st.markdown("### اكتب ردك")
    recorded = [c["label"] for c in avatar_clips().values()]
    if recorded:
        st.caption("جمل لها Avatar مسجّل (اضغط لإدراجها):")
        qcols = st.columns(len(recorded))
        for qc, lab in zip(qcols, recorded):
            qc.button("" + lab, key=f"q_{lab}", width="stretch", on_click=lambda t=lab: ss.update(reply_text=t))
    st.text_area("الرد", key="reply_text", height=100, label_visibility="collapsed",
                 placeholder="اكتب ردًا قصيرًا وواضحًا.")
    draft_reply = ss.get("reply_text", "")
    if draft_reply.strip():
        plan = reply_plan(draft_reply)
        st.markdown("**مطابقة الرد مع البيانات** (يتحدّث عند الخروج من مربع النص أو Ctrl+Enter)")
        st.markdown(chips(plan), unsafe_allow_html=True)
        st.markdown("<div style='font-size:.85rem;color:#5E7069'>"
                    "<span class='chip sentence' style='padding:1px 10px'>جملة مسجّلة (Avatar)</span> "
                    "<span class='chip spelled' style='padding:1px 10px'>تهجئة كاملة</span> "
                    "<span class='chip partial' style='padding:1px 10px'>تهجئة ناقصة</span> "
                    "<span class='chip none' style='padding:1px 10px'>غير مدعومة</span></div>", unsafe_allow_html=True)
        notes = unsupported_notes(plan)
        if notes:
            st.markdown("<div class='bad'>" + "<br>".join(notes) + "<br>اكتبها بالحروف العربية إن أمكن (مثل «ثلاث» بدل «3»).</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown("<div class='ok'>كل الكلمات يمكن عرضها من البيانات.</div>", unsafe_allow_html=True)
    st.button("إرسال للمريض ←", type="primary", on_click=send_reply, disabled=not draft_reply.strip(), width="stretch")
    st.caption("البرنامج لا يقترح دواءً أو جرعة. أي تعليمات دوائية يكتبها الصيدلي بنفسه بعد مراجعة الوصفة.")
    if ss.reply:
        st.markdown(f"<div class='ok'>آخر رد أُرسل للمريض ({escape(ss.reply['time'])}): {escape(ss.reply['text'])}</div>", unsafe_allow_html=True)

    st.markdown("### سجل المحادثة")
    if not ss.log:
        st.caption("لا رسائل بعد.")
    for t, who, text in reversed(ss.log):
        st.markdown(f"<div class='log-item'><b>{escape(who)}</b> · {escape(t)} — {escape(text)}</div>", unsafe_allow_html=True)

# ============================== للمطوّرين ==============================
with st.expander("للمطوّرين: التدريب والبيانات"):

    @st.fragment(run_every=4)
    def jobs_panel():
        st.markdown("**نموذج الحروف (ArASL)**")
        line = "موجود" if MODEL_PATH.exists() else "غير مدرّب"
        mf = ROOT / "models" / "labels.json"
        if mf.exists():
            try:
                line += f" · دقة الاختبار على صور ArASL {json.loads(mf.read_text(encoding='utf-8')).get('test_acc', 0):.1%}"
            except Exception:
                pass
        st.write(line)

        st.markdown("**الجمل (من فيديوهاتكم)**")
        counts = {}
        if VIDEO_DIR.exists():
            for d in sorted(p for p in VIDEO_DIR.iterdir() if p.is_dir()):
                counts[d.name if d.name.startswith("_") else d.name.replace("_", " ")] = sum(1 for f in d.iterdir() if f.suffix.lower() in
                                                       {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"})
        av_counts = {}
        if AVATAR_VIDEO_DIR.exists():
            for d in sorted(p for p in AVATAR_VIDEO_DIR.iterdir() if p.is_dir()):
                av_counts[d.name.replace("_", " ")] = sum(1 for f in d.iterdir() if f.suffix.lower() in
                                                          {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"})
        if av_counts:
            st.write("فيديوهات الصيدلي (Avatar): " + " · ".join(f"{k}: {v}" for k, v in av_counts.items()))
        patient_counts = {k: v for k, v in counts.items() if not k.startswith("_")}
        if counts:
            st.write("فيديوهات المريض (تعرّف): " + " · ".join(f"{k}: {v}" for k, v in patient_counts.items())
                     + (f" · أمثلة «غير ذلك»: {counts.get('_other', 0)}" if "_other" in counts else ""))
            if patient_counts and min(patient_counts.values()) < 3:
                st.caption("أقل من 3 فيديوهات لجملة: التدريب يعتمد على نسخ معدّلة من نفس الفيديو، والدقة الفعلية مع أشخاص آخرين غير مضمونة.")
        else:
            st.write(f"لا توجد فيديوهات. ضعي كل جملة في مجلد باسمها داخل `{VIDEO_DIR.relative_to(ROOT)}`، "
                     "مثل `data\\sentences\\عندي صداع\\1.mp4`.")
        if META_PATH.exists():
            try:
                m = json.loads(META_PATH.read_text(encoding="utf-8"))
                kind = "على فيديوهات لم تدخل التدريب" if m.get("honest_check") else "على نسخ معدّلة من فيديوهات التدريب (تقدير متفائل)"
                st.write(f"نموذج الجمل: {', '.join(l for l in m['labels'] if not l.startswith('_'))} · دقة {m.get('check_acc', 0):.0%} {kind}")
            except Exception:
                pass
        st.write("Avatar مسجّل لـ: " + ("، ".join(c["label"] for c in avatar_clips().values()) or "لا شيء بعد"))

        cols = st.columns(len(JOBS))
        busy = any(job_running(n) for n in JOBS)
        for col, (name, (title, _)) in zip(cols, JOBS.items()):
            disabled = busy or (name == "extract" and not (counts or av_counts)) or \
                (name == "sentences" and not (ROOT / "data" / "landmarks").exists()) or \
                (name == "check" and not SENT_MODEL_PATH.exists())
            if col.button(title, key=f"job_{name}", disabled=disabled, width="stretch"):
                start_job(name)
                busy = True
        for name, (title, _) in JOBS.items():
            tail = log_tail(name)
            if job_running(name) or (tail and (LOG_DIR / f"{name}.log").exists()):
                st.caption(f"{title}" + (" — يعمل الآن…" if job_running(name) else " — آخر تشغيل"))
                if tail:
                    st.code(tail, language=None)

    jobs_panel()

    st.write(f"قاموس إشارات الكلمات: {dictionary_size()} كلمة في `{WORD_DIR.relative_to(ROOT)}`.")
    if st.checkbox("مراجعة ربط فئات ArASL بالحروف") and ds_ready():
        st.caption("تأكدي أن كل صورة تطابق حرفها، خصوصًا (ta/taa و ya/yaa). التعديل في app/labels.py ثم إعادة التدريب.")
        ds = get_dataset()
        names = list(getattr(ds.features.get("label"), "names", None) or HF_NAMES)
        lbls = labels()
        cols = st.columns(8)
        for i, name in enumerate(names):
            with cols[i % 8]:
                img = first_sample(i)
                if img is not None:
                    st.image(img, width="stretch")
                flag = "" if name.strip() in {"ta", "taa", "ya", "yaa"} else ""
                st.markdown(f"**{flag}{lbls[i] if i < len(lbls) else '?'}**  \n`{name.strip()}`")
