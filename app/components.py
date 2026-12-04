"""Browser-side pieces: live cameras, sign player, avatar player and text-to-speech.

Built with st.components.v2 so they run in the page (the browser asks for
camera permission) and send data back to Python.
"""
import base64
from io import BytesIO

import streamlit as st

BTN_CSS = """
button{flex:1 1 auto;min-height:44px;border-radius:999px;border:1px solid #EADFC8;background:#fff;color:#16302A;font:inherit;font-size:15px;cursor:pointer;padding:0 14px}
button.primary{background:#065F46;color:#fff;border-color:#065F46}
button:disabled{opacity:.45;cursor:default}
.row{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap}
.msg{font-size:14px;color:#5E7069;margin:8px 0 0}
.msg.err{color:#B5532F}
"""

# ================================================================ letters camera (ArASL)
_CAM_HTML = """
<div class="cam">
  <div class="stage">
    <video playsinline muted></video>
    <div class="guide"></div>
    <div class="off">الكاميرا متوقفة</div>
  </div>
  <div class="row">
    <button class="start primary">تشغيل الكاميرا</button>
    <button class="toggle" disabled>إيقاف التعرّف</button>
    <button class="stop" disabled>إيقاف الكاميرا</button>
  </div>
  <p class="msg">سيطلب المتصفح إذن استخدام الكاميرا. ضع يدك داخل المربع، بإضاءة جيدة وخلفية بسيطة.</p>
</div>
"""
_CAM_CSS = BTN_CSS + """
.cam{font-family:'IBM Plex Sans Arabic',Tahoma,sans-serif;direction:rtl}
.stage{position:relative;aspect-ratio:4/3;background:#0B2E25;border-radius:28px;overflow:hidden}
video{width:100%;height:100%;object-fit:cover;transform:scaleX(-1);display:block}
.guide{position:absolute;top:50%;left:50%;width:62%;aspect-ratio:1;transform:translate(-50%,-50%);border:3px dashed #A7F3D0;border-radius:14px;box-shadow:0 0 0 999px rgba(0,0,0,.25);pointer-events:none}
.off{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#cfe3e4;font-size:18px}
"""
_CAM_JS = """
export default function (component) {
  const { parentElement, setTriggerValue, data } = component;
  const $ = (s) => parentElement.querySelector(s);
  const video = $("video"), off = $(".off"), msg = $(".msg");
  const startBtn = $(".start"), toggleBtn = $(".toggle"), stopBtn = $(".stop");
  const ready = !!(data && data.ready);
  const W = (window.__waslCam = window.__waslCam || { stream: null, sending: true });
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  let timer = null;
  function setMsg(t, err) { msg.textContent = t; msg.className = err ? "msg err" : "msg"; }
  function ui() {
    const on = !!W.stream;
    off.style.display = on ? "none" : "flex";
    startBtn.disabled = on; stopBtn.disabled = !on; toggleBtn.disabled = !on || !ready;
    toggleBtn.textContent = W.sending ? "إيقاف التعرّف" : "استئناف التعرّف";
    if (on && !ready) setMsg("الكاميرا تعمل، لكن نموذج الحروف غير مدرّب بعد، لذلك لا يُرسل شيء للتعرّف.", true);
    else if (on) setMsg(W.sending ? "التعرّف المباشر يعمل. ثبّت يدك داخل المربع لحظة." : "التعرّف متوقف مؤقتًا.");
  }
  function grab() {
    if (!W.stream || !W.sending || !ready || video.readyState < 2) return;
    const vw = video.videoWidth, vh = video.videoHeight, side = Math.min(vw, vh) * 0.62;
    canvas.getContext("2d").drawImage(video, (vw - side) / 2, (vh - side) / 2, side, side, 0, 0, 128, 128);
    setTriggerValue("frame", canvas.toDataURL("image/jpeg", 0.85));
  }
  function attach() {
    if (!W.stream) return;
    video.srcObject = W.stream; video.play().catch(() => {});
    clearInterval(timer); timer = setInterval(grab, 700);
  }
  startBtn.onclick = async () => {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { setMsg("المتصفح لا يدعم الكاميرا هنا. افتح التطبيق من localhost أو عبر https.", true); return; }
    setMsg("بانتظار إذن الكاميرا من المتصفح…");
    try { W.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false }); W.sending = true; attach(); ui(); }
    catch (e) { setMsg("لم يُمنح إذن الكاميرا. اسمح بها من أيقونة القفل بجانب العنوان ثم أعد المحاولة.", true); }
  };
  toggleBtn.onclick = () => { W.sending = !W.sending; ui(); };
  stopBtn.onclick = () => { if (W.stream) W.stream.getTracks().forEach((t) => t.stop()); W.stream = null; clearInterval(timer); video.srcObject = null; ui(); setMsg("أُوقفت الكاميرا."); };
  attach(); ui();
  return () => clearInterval(timer);
}
"""
_camera = st.components.v2.component("wasl_camera", html=_CAM_HTML, css=_CAM_CSS, js=_CAM_JS)


def camera(ready: bool, key: str = "wasl_cam"):
    """Latest letter frame as a data URL (only on the rerun it arrived), else None."""
    result = _camera(key=key, data={"ready": bool(ready)}, on_frame_change=lambda: None)
    return getattr(result, "frame", None)


def decode_frame(data_url: str):
    from PIL import Image
    return Image.open(BytesIO(base64.b64decode(data_url.split(",", 1)[1]))).convert("RGB")


# ================================================================ sentence camera (MediaPipe landmarks)
MP_VERSION = "0.10.14"
_SENT_HTML = """
<div class="cam">
  <div class="stage">
    <video playsinline muted></video>
    <canvas class="overlay"></canvas>
    <div class="rec">يسجّل الإشارة</div>
    <div class="off">الكاميرا متوقفة</div>
  </div>
  <div class="row">
    <button class="start">تشغيل الكاميرا</button>
    <button class="go primary" disabled>ابدأ الإشارة</button>
    <button class="done" disabled>تم</button>
    <button class="stop" disabled>إيقاف الكاميرا</button>
  </div>
  <p class="msg">شغّلي الكاميرا، ثم اضغطي «ابدأ الإشارة» وأدّي الجملة وأنزلي يديك.</p>
</div>
"""
_SENT_CSS = _CAM_CSS + """
.overlay{position:absolute;inset:0;width:100%;height:100%;transform:scaleX(-1);pointer-events:none}
.rec{position:absolute;top:10px;right:12px;background:#D97757;color:#fff;border-radius:999px;padding:2px 12px;font-size:14px;display:none}
button.go{font-size:17px;font-weight:700}
"""
_SENT_JS = """
const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@__V__";
const POSE_IDX = [0, 11, 12, 13, 14, 15, 16];
async function loadLandmarkers(G) {
  if (G.hands) return;
  const V = await import(MP + "/vision_bundle.mjs");
  const files = await V.FilesetResolver.forVisionTasks(MP + "/wasm");
  const mk = async (Cls, url, extra) => {
    for (const delegate of ["GPU", "CPU"]) {
      try { return await Cls.createFromOptions(files, { baseOptions: { modelAssetPath: url, delegate }, runningMode: "VIDEO", ...extra }); }
      catch (e) { if (delegate === "CPU") throw e; }
    }
  };
  G.hands = await mk(V.HandLandmarker, "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task", { numHands: 2, minHandDetectionConfidence: 0.4, minTrackingConfidence: 0.4 });
  G.pose = await mk(V.PoseLandmarker, "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task", {});
}
export default function (component) {
  const { parentElement, setTriggerValue, data } = component;
  const $ = (s) => parentElement.querySelector(s);
  const video = $("video"), overlay = $(".overlay"), off = $(".off"), msg = $(".msg"), rec = $(".rec");
  const startBtn = $(".start"), goBtn = $(".go"), doneBtn = $(".done"), stopBtn = $(".stop");
  const ready = !!(data && data.ready);
  const G = (window.__waslSent = window.__waslSent || { stream: null, hands: null, pose: null, seg: 0 });
  let raf = null, lastTs = 0;
  // recording state lives on G so a Streamlit rerun does not lose it
  G.rec = G.rec || null;   // {buf, start, sawHands, lastSeen}
  const setMsg = (t, err) => { msg.textContent = t; msg.className = err ? "msg err" : "msg"; };
  function ui() {
    const on = !!G.stream, loaded = !!G.hands;
    off.style.display = on ? "none" : "flex";
    startBtn.disabled = on; stopBtn.disabled = !on;
    goBtn.disabled = !on || !loaded || !ready || !!G.rec;
    doneBtn.disabled = !G.rec;
    rec.style.display = G.rec ? "block" : "none";
    if (on && !ready) setMsg("نموذج الجمل غير مدرّب بعد.", true);
  }
  function finish(why) {
    const r = G.rec; G.rec = null; ui();
    if (!r) return;
    if (!r.sawHands) { setMsg("لم تظهر اليدان؛ اضغطي «ابدأ الإشارة» وحاولي مرة ثانية.", true); return; }
    G.seg += 1;
    setTriggerValue("segment", { frames: r.buf.slice(-140), seg: G.seg, final: true, manual: true });
    setMsg("انتهى التسجيل وجاري التعرّف… للإشارة التالية اضغطي «ابدأ الإشارة».");
  }
  function draw(frame, aspect) {
    const c = overlay, ctx = c.getContext("2d");
    c.width = video.clientWidth; c.height = video.clientHeight;
    ctx.clearRect(0, 0, c.width, c.height);
    const px = (p) => [p[0] / aspect * c.width, p[1] * c.height];
    ctx.fillStyle = "#A7F3D0";
    for (const h of frame.hands) for (const p of h) { const [x, y] = px(p); ctx.fillRect(x - 2, y - 2, 4, 4); }
    if (frame.pose) { ctx.fillStyle = "#D97757"; for (const p of frame.pose) { const [x, y] = px(p); ctx.fillRect(x - 3, y - 3, 6, 6); } }
  }
  function loop() {
    raf = requestAnimationFrame(loop);
    if (!G.stream || !G.hands || video.readyState < 2) return;
    const now = performance.now();
    if (now - lastTs < 60) return;          // ~16 fps
    lastTs = now;
    const aspect = video.videoWidth / video.videoHeight;
    const hr = G.hands.detectForVideo(video, now), pr = G.pose.detectForVideo(video, now);
    const pl = pr.landmarks && pr.landmarks[0];
    const frame = {
      pose: pl ? POSE_IDX.map((k) => [pl[k].x * aspect, pl[k].y]) : null,
      hands: (hr.landmarks || []).map((h) => h.map((p) => [p.x * aspect, p.y])),
    };
    draw(frame, aspect);
    const r = G.rec;
    if (!r) return;
    r.buf.push(frame);
    if (frame.hands.length) { r.sawHands = true; r.lastSeen = now; }
    if (r.sawHands && now - r.lastSeen > 800) finish("hands down");
    else if (now - r.start > 8000) finish("time");
    else if (!r.sawHands && now - r.start > 5000) finish("no hands");
  }
  startBtn.onclick = async () => {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { setMsg("المتصفح لا يدعم الكاميرا هنا. افتح التطبيق من localhost أو عبر https.", true); return; }
    setMsg("بانتظار إذن الكاميرا من المتصفح…");
    try { G.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false }); }
    catch (e) { setMsg("لم يُمنح إذن الكاميرا. اسمح بها من أيقونة القفل بجانب العنوان ثم أعد المحاولة.", true); return; }
    video.srcObject = G.stream; video.play().catch(() => {}); ui();
    setMsg("تحميل نموذج تتبّع اليدين (أول مرة يحتاج إنترنت)…");
    try { await loadLandmarkers(G); setMsg("جاهز. اضغطي «ابدأ الإشارة» ثم أدّي الجملة."); ui(); }
    catch (e) { setMsg("تعذّر تحميل MediaPipe في المتصفح: " + e, true); }
  };
  goBtn.onclick = () => { G.rec = { buf: [], start: performance.now(), sawHands: false, lastSeen: 0 }; ui(); setMsg("يسجّل… أدّي الجملة كاملة ثم أنزلي يديك (أو اضغطي «تم»)."); };
  doneBtn.onclick = () => finish("button");
  stopBtn.onclick = () => { G.rec = null; if (G.stream) G.stream.getTracks().forEach((t) => t.stop()); G.stream = null; video.srcObject = null; ui(); setMsg("أُوقفت الكاميرا."); };
  if (G.stream) { video.srcObject = G.stream; video.play().catch(() => {}); }
  ui(); loop();
  return () => cancelAnimationFrame(raf);
}
""".replace("__V__", MP_VERSION)
_sentence_camera = st.components.v2.component("wasl_sentence_camera", html=_SENT_HTML, css=_SENT_CSS, js=_SENT_JS)


def sentence_camera(ready: bool, key: str = "wasl_sent_cam"):
    """A finished signing segment {"frames": [...], "ms": int} on the rerun it arrived, else None."""
    result = _sentence_camera(key=key, data={"ready": bool(ready)}, on_segment_change=lambda: None)
    return getattr(result, "segment", None)


# ================================================================ letter-image player
_PLAYER_HTML = '<div class="player"></div>'
_PLAYER_CSS = """
.player{font-family:'IBM Plex Sans Arabic',Tahoma,sans-serif;direction:rtl;color:#16302A}
.screen{display:flex;flex-direction:column;align-items:center;gap:6px;background:#fff;border:none;box-shadow:0 6px 24px rgba(6,95,70,.08);border-radius:28px;padding:14px}
.screen img{width:min(260px,70vw);aspect-ratio:1;object-fit:contain;border-radius:12px;background:#FFF8E7}
.cap{font-size:34px;font-weight:800;line-height:1.1}
.sub{font-size:14px;color:#5E7069}
.ctrl{display:flex;gap:8px;margin:10px 0;flex-wrap:wrap}
.ctrl button{flex:1 1 auto;min-height:44px;border-radius:999px;border:1px solid #EADFC8;background:#fff;color:#16302A;font:inherit;font-size:15px;cursor:pointer}
.ctrl button.primary{background:#065F46;color:#fff;border-color:#065F46}
.strip{display:flex;gap:10px;overflow-x:auto;padding:4px 2px 8px;scroll-snap-type:x mandatory}
.word{display:flex;gap:4px;padding:6px;border-radius:12px;background:#E3FBF0;flex:none;scroll-snap-align:start}
.tile{width:62px;text-align:center;border:2px solid transparent;border-radius:10px;background:#fff;padding:3px;cursor:pointer}
.tile img{width:54px;height:54px;object-fit:cover;border-radius:6px;display:block;margin:0 auto}
.tile b{font-size:16px}
.tile.on{border-color:#D97757}
.empty{padding:18px;text-align:center;color:#5E7069;background:#fff;border-radius:14px}
"""
_PLAYER_JS = """
export default function (component) {
  const { parentElement, data } = component;
  const root = parentElement.querySelector(".player");
  const items = (data && data.items) || [];
  if (!items.length) { root.innerHTML = '<div class="empty">لا توجد صور حروف لهذا الجزء من الرد.</div>'; return; }
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const words = [];
  items.forEach((it, i) => { (words[it.w] = words[it.w] || []).push(i); });
  root.innerHTML =
    '<div class="screen"><img alt=""><div class="cap"></div><div class="sub"></div></div>' +
    '<div class="ctrl"><button class="prev">→ السابق</button><button class="play primary">تشغيل</button><button class="next">التالي ←</button></div>' +
    '<div class="strip">' + words.filter(Boolean).map((idxs) => '<div class="word">' + idxs.map((i) =>
      '<div class="tile" data-i="' + i + '"><img src="' + items[i].src + '" alt=""><b>' + esc(items[i].label) + "</b></div>").join("") + "</div>").join("") + "</div>";
  const img = root.querySelector(".screen img"), cap = root.querySelector(".cap"), sub = root.querySelector(".sub");
  const tiles = [...root.querySelectorAll(".tile")], playBtn = root.querySelector(".play");
  let cur = 0, timer = null;
  function show(i) {
    cur = (i + items.length) % items.length;
    const it = items[cur];
    img.src = it.src; cap.textContent = it.label;
    sub.textContent = (it.kind === "word" ? "إشارة كلمة: " : "تهجئة كلمة: ") + it.word + "  (" + (cur + 1) + "/" + items.length + ")";
    tiles.forEach((t) => t.classList.toggle("on", +t.dataset.i === cur));
    const on = tiles.find((t) => +t.dataset.i === cur);
    if (on) on.scrollIntoView({ block: "nearest", inline: "center" });
  }
  function stop() { clearInterval(timer); timer = null; playBtn.textContent = "تشغيل"; }
  playBtn.onclick = () => {
    if (timer) return stop();
    if (cur >= items.length - 1) show(0);
    playBtn.textContent = "إيقاف";
    timer = setInterval(() => { if (cur >= items.length - 1) return stop(); show(cur + 1); }, 1100);
  };
  root.querySelector(".prev").onclick = () => { stop(); show(cur - 1); };
  root.querySelector(".next").onclick = () => { stop(); show(cur + 1); };
  tiles.forEach((t) => (t.onclick = () => { stop(); show(+t.dataset.i); }));
  show(0);
  return () => clearInterval(timer);
}
"""
_player = st.components.v2.component("wasl_player", html=_PLAYER_HTML, css=_PLAYER_CSS, js=_PLAYER_JS)


def image_to_data_url(img, size=192) -> str:
    img = img.copy()
    img.thumbnail((size, size))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def file_to_data_url(path) -> str:
    ext = path.suffix.lower().lstrip(".")
    mime = {"jpg": "jpeg"}.get(ext, ext)
    return f"data:image/{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def sign_player(items, key="wasl_player"):
    """items: [{"src": data_url, "label": str, "word": str, "w": word_index, "kind": "letter"|"word"}]"""
    _player(key=key, data={"items": items})


# ================================================================ skeleton avatar (replays recorded motion)
_AV_HTML = """
<div class="av">
  <canvas width="420" height="420"></canvas>
  <div class="cap"></div>
  <div class="row"><button class="play primary">تشغيل</button><button class="slow">السرعة: 1×</button></div>
</div>
"""
_AV_CSS = BTN_CSS + """
.av{font-family:'IBM Plex Sans Arabic',Tahoma,sans-serif;direction:rtl;background:#fff;border:none;box-shadow:0 6px 24px rgba(6,95,70,.08);border-radius:28px;padding:12px;text-align:center}
canvas{width:min(420px,100%);aspect-ratio:1;background:linear-gradient(#FFF8E7,#E3FBF0);border-radius:24px}
.cap{font-size:20px;font-weight:800;color:#16302A;margin-top:6px}
"""
_AV_JS = """
const EDGES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
const NOSE = 0, LS = 1, RS = 2, LE = 3, RE = 4, LW = 5, RW = 6;
function hypot(a, b) { return Math.hypot(a[0] - b[0], a[1] - b[1]); }
function splitHands(f) {
  // left/right by distance to pose wrists (same rule as Python)
  const hs = f.hands || [];
  if (!f.pose || !hs.length) return [null, hs[0] || null];
  const lw = f.pose[LW], rw = f.pose[RW];
  if (hs.length === 1) return hypot(hs[0][0], lw) < hypot(hs[0][0], rw) ? [hs[0], null] : [null, hs[0]];
  const keep = hypot(hs[0][0], lw) + hypot(hs[1][0], rw), swap = hypot(hs[1][0], lw) + hypot(hs[0][0], rw);
  return keep <= swap ? [hs[0], hs[1]] : [hs[1], hs[0]];
}
export default function (component) {
  const { parentElement, data } = component;
  const clips = (data && data.clips) || [];
  const canvas = parentElement.querySelector("canvas"), ctx = canvas.getContext("2d");
  const cap = parentElement.querySelector(".cap"), playBtn = parentElement.querySelector(".play"), slowBtn = parentElement.querySelector(".slow");
  if (!clips.length) { cap.textContent = "لا توجد حركة مسجّلة لهذه الجملة"; playBtn.disabled = true; return; }
  let ci = 0, fi = 0, timer = null, speed = 1, last = { pose: null, left: null, right: null }, ref = null;
  function refOf(clip) {
    const cs = clip.frames.filter((f) => f.pose).map((f) => [[(f.pose[LS][0] + f.pose[RS][0]) / 2, (f.pose[LS][1] + f.pose[RS][1]) / 2], hypot(f.pose[LS], f.pose[RS]) || 0.2]);
    if (!cs.length) return [[0.5, 0.5], 0.25];
    return [[cs.reduce((s, c) => s + c[0][0], 0) / cs.length, cs.reduce((s, c) => s + c[0][1], 0) / cs.length], cs.reduce((s, c) => s + c[1], 0) / cs.length];
  }
  function P(p) { const S = canvas.width / 4.2; return [canvas.width / 2 + (p[0] - ref[0][0]) / ref[1] * S, canvas.height * 0.42 + (p[1] - ref[0][1]) / ref[1] * S]; }
  function line(a, b, w, col) { const A = P(a), B = P(b); ctx.strokeStyle = col; ctx.lineWidth = w; ctx.lineCap = "round"; ctx.beginPath(); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]); ctx.stroke(); }
  function drawHand(h, col) {
    if (!h) return;
    for (const [a, b] of EDGES) line(h[a], h[b], 4, col);
    ctx.fillStyle = col; for (const p of h) { const [x, y] = P(p); ctx.beginPath(); ctx.arc(x, y, 3.2, 0, 7); ctx.fill(); }
  }
  function render() {
    const clip = clips[ci], f = clip.frames[fi];
    const [l, r] = splitHands(f);
    if (f.pose) last.pose = f.pose;
    last.left = l || (fi % 4 ? last.left : null); last.right = r || (fi % 4 ? last.right : null);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const p = last.pose;
    if (p) {
      const S = canvas.width / 4.2, sw = hypot(p[LS], p[RS]) / ref[1] * S;
      // body
      const A = P(p[LS]), B = P(p[RS]);
      ctx.fillStyle = "#065F46"; ctx.beginPath(); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]); ctx.lineTo(B[0] - sw * 0.08, canvas.height); ctx.lineTo(A[0] + sw * 0.08, canvas.height); ctx.closePath(); ctx.fill();
      line([(p[LS][0] + p[RS][0]) / 2, (p[LS][1] + p[RS][1]) / 2], p[NOSE], sw * 0.22, "#e7c9a9");
      const N = P(p[NOSE]); ctx.fillStyle = "#e7c9a9"; ctx.beginPath(); ctx.arc(N[0], N[1], sw * 0.36, 0, 7); ctx.fill();
      ctx.fillStyle = "#16302A"; ctx.beginPath(); ctx.arc(N[0] - sw * 0.12, N[1] - sw * 0.05, 3, 0, 7); ctx.arc(N[0] + sw * 0.12, N[1] - sw * 0.05, 3, 0, 7); ctx.fill();
      for (const [s, e, w, hand] of [[LS, LE, LW, last.left], [RS, RE, RW, last.right]]) {
        line(p[s], p[e], sw * 0.16, "#0B7A5B");
        const end = hand ? hand[0] : p[w];
        line(p[e], end, sw * 0.13, "#e7c9a9");
      }
    }
    drawHand(last.left, "#D97757"); drawHand(last.right, "#16302A");
    cap.textContent = clip.label + "  (" + (ci + 1) + "/" + clips.length + ")";
  }
  function setClip(i) { ci = i; fi = 0; ref = refOf(clips[ci]); last = { pose: null, left: null, right: null }; render(); }
  function stop() { clearInterval(timer); timer = null; playBtn.textContent = "تشغيل"; }
  function start() {
    stop(); playBtn.textContent = "إيقاف";
    const fps = clips[ci].fps || 25;
    timer = setInterval(() => {
      fi++;
      if (fi >= clips[ci].frames.length) {
        if (ci < clips.length - 1) { setClip(ci + 1); start(); return; }
        stop(); return;
      }
      render();
    }, 1000 / (fps * speed));
  }
  playBtn.onclick = () => { if (timer) stop(); else { if (ci === clips.length - 1 && fi >= clips[ci].frames.length - 1) setClip(0); start(); } };
  slowBtn.onclick = () => { speed = speed === 1 ? 0.5 : speed === 0.5 ? 0.25 : 1; slowBtn.textContent = "السرعة: " + speed + "×"; if (timer) start(); };
  setClip(0);
  return () => clearInterval(timer);
}
"""
_avatar = st.components.v2.component("wasl_avatar", html=_AV_HTML, css=_AV_CSS, js=_AV_JS)


def avatar_player(clips, key="wasl_avatar"):
    """clips: [{"label": str, "fps": float, "frames": [{"pose":..., "hands":...}]}] recorded motion only."""
    _avatar(key=key, data={"clips": clips})


# ================================================================ speech
_SPEAK_HTML = '<div class="sp"><button>استمع للنص</button><span class="note"></span></div>'
_SPEAK_CSS = """
.sp{font-family:'IBM Plex Sans Arabic',Tahoma,sans-serif;direction:rtl;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
button{min-height:44px;border-radius:999px;border:1px solid #065F46;background:#065F46;color:#fff;font:inherit;font-size:15px;padding:0 18px;cursor:pointer}
.note{font-size:13px;color:#B5532F}
"""
_SPEAK_JS = """
export default function (component) {
  const { parentElement, data } = component;
  const btn = parentElement.querySelector("button"), note = parentElement.querySelector(".note");
  const text = (data && data.text) || "";
  btn.disabled = !text;
  btn.onclick = () => {
    if (!("speechSynthesis" in window)) { note.textContent = "المتصفح لا يدعم النطق؛ استخدم زر gTTS."; return; }
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = "ar-SA"; u.rate = 0.9;
    const v = speechSynthesis.getVoices().find((x) => x.lang && x.lang.toLowerCase().startsWith("ar"));
    if (v) u.voice = v; else note.textContent = "لا يوجد صوت عربي مثبّت في المتصفح؛ إن لم تسمع شيئًا استخدم زر gTTS.";
    speechSynthesis.speak(u);
  };
}
"""
_speak = st.components.v2.component("wasl_speak", html=_SPEAK_HTML, css=_SPEAK_CSS, js=_SPEAK_JS)


def speak_button(text: str, key: str):
    _speak(key=key, data={"text": text})
