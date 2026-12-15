// SignSense frontend: webcam -> WebSocket -> landmarks/labels; mic -> Whisper -> sign cards.
const $ = (id) => document.getElementById(id);

// ---------- Sign -> Text ----------
const video = $("video"), overlay = $("overlay"), ctx = overlay.getContext("2d");
const grab = document.createElement("canvas");
grab.width = 320; grab.height = 240;
const HAND_EDGES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
let ws = null, streaming = false, waiting = false;

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/sign`);
  ws.onopen = () => setStatus("connected", true);
  ws.onclose = () => { setStatus("disconnected – retrying", false); waiting = false; setTimeout(connect, 1500); };
  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    if (msg.type === "frame") {
      waiting = false;
      drawHands(msg.hands);
      $("live-label").textContent = msg.label ? `${msg.label} ${Math.round(msg.confidence * 100)}%` : "–";
      if (msg.committed) flash();
    } else if (msg.type === "error") {
      waiting = false;
      console.warn(msg.error);
    }
    if ("sentence" in msg) $("sentence").textContent = msg.sentence || "…";
  };
}

function setStatus(text, ok) { const s = $("status"); s.textContent = text; s.className = "pill" + (ok ? " ok" : ""); }
function flash() { const el = $("sentence"); el.style.borderColor = "var(--ok)"; setTimeout(() => el.style.borderColor = "", 250); }
function send(obj) { if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj)); }

function drawHands(hands) {
  overlay.width = overlay.clientWidth; overlay.height = overlay.clientHeight;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  for (const h of hands || []) {
    const pts = h.landmarks.map(([x, y]) => [x * overlay.width, y * overlay.height]);
    ctx.strokeStyle = "#3ecf8e"; ctx.lineWidth = 3;
    for (const [a, b] of HAND_EDGES) { ctx.beginPath(); ctx.moveTo(...pts[a]); ctx.lineTo(...pts[b]); ctx.stroke(); }
    ctx.fillStyle = "#ed1c24";
    for (const [x, y] of pts) { ctx.beginPath(); ctx.arc(x, y, 4, 0, 2 * Math.PI); ctx.fill(); }
  }
}

function loop() {
  if (!streaming) return;
  if (!waiting && ws && ws.readyState === WebSocket.OPEN && video.readyState >= 2) {
    grab.getContext("2d").drawImage(video, 0, 0, grab.width, grab.height);
    waiting = true;  // wait for the reply before sending the next frame (backpressure)
    send({ frame: grab.toDataURL("image/jpeg", 0.7) });
  }
  setTimeout(loop, 80); // at most ~12 fps
}

$("cam-btn").onclick = async () => {
  if (streaming) {
    streaming = false;
    video.srcObject.getTracks().forEach((t) => t.stop());
    video.srcObject = null; drawHands([]);
    $("cam-btn").textContent = "Start camera";
    return;
  }
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    streaming = true; $("cam-btn").textContent = "Stop camera"; loop();
  } catch (err) { alert("Camera unavailable: " + err.message); }
};
$("space-btn").onclick = () => send({ action: "space" });
$("back-btn").onclick = () => send({ action: "backspace" });
$("clear-btn").onclick = () => send({ action: "clear" });
$("speak-btn").onclick = () => {
  const text = $("sentence").textContent.replace("…", "").trim();
  if (text) speechSynthesis.speak(new SpeechSynthesisUtterance(text));
};

// ---------- Speech -> Sign ----------
let recorder = null, chunks = [];

$("rec-btn").onclick = async () => {
  const btn = $("rec-btn");
  if (recorder && recorder.state === "recording") { recorder.stop(); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recorder = new MediaRecorder(stream);
    chunks = [];
    recorder.ondataavailable = (e) => chunks.push(e.data);
    recorder.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      btn.classList.remove("recording"); btn.textContent = "⏳ Transcribing…"; btn.disabled = true;
      const form = new FormData();
      form.append("audio", new Blob(chunks, { type: recorder.mimeType }), "speech.webm");
      try {
        const res = await fetch("/api/speech-to-sign", { method: "POST", body: form });
        if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
        showTranslation(await res.json());
      } catch (err) { $("transcript").textContent = "Error: " + err.message; }
      btn.disabled = false; btn.textContent = "🎙️ Start recording";
    };
    recorder.start();
    btn.classList.add("recording"); btn.textContent = "⏹ Stop recording";
  } catch (err) { alert("Microphone unavailable: " + err.message); }
};

$("text-form").onsubmit = async (e) => {
  e.preventDefault();
  const text = $("text-input").value.trim();
  if (!text) return;
  const res = await fetch("/api/text-to-sign", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }),
  });
  showTranslation(await res.json());
};

function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }

function showTranslation(data) {
  $("transcript").textContent = data.text || "(nothing heard)";
  $("gloss").textContent = data.gloss || "…";
  $("engine").textContent = data.engine ? `via ${data.engine}` : "";
  const cards = $("cards"); cards.replaceChildren();
  for (const t of data.tokens || []) {
    const card = el("div", "card" + (t.type === "fingerspell" ? " fs" : ""));
    if (t.type === "sign") {
      card.append(el("div", "emoji", t.emoji), el("div", "g", t.gloss), el("div", "d", t.description));
    } else {
      card.append(el("div", "emoji", "🔤"), el("div", "g", "fs-" + t.gloss), el("div", "d", "Fingerspell:"));
      const row = el("div", "letters");
      for (const l of t.letters) { const s = el("span", "letter", l.letter); s.title = l.description; row.append(s); }
      card.append(row);
    }
    cards.append(card);
  }
  playThrough(cards.children);
}

// Highlight each sign in order, like a slow "playback" of the sentence.
let playTimer = null;
function playThrough(children) {
  clearInterval(playTimer);
  let i = 0;
  playTimer = setInterval(() => {
    [...children].forEach((c, j) => c.classList.toggle("active", j === i));
    if (++i > children.length) clearInterval(playTimer);
  }, 900);
}

fetch("/api/health").then((r) => r.json()).then((h) => {
  const gpu = h.gpu && h.gpu.available ? `${h.gpu.backend.toUpperCase()} · ${h.gpu.device}` : "CPU";
  document.title = `SignSense (${gpu})`;
}).catch(() => {});
connect();
