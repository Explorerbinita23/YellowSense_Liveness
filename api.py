"""
api.py — YellowSense Liveness Detection REST API
--------------------------------------------------
FastAPI server that exposes the KYC liveness pipeline over HTTP.

Flow for clients:
  1. POST /session/start          → get session_id
  2. POST /session/{id}/frame     → send one camera frame, get live result
     (repeat until is_terminal=true)
  3. GET  /session/{id}/result    → fetch final verdict any time after terminal

Run:
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Test in browser:
    Open  http://localhost:8000/        → live webcam test page
    Open  http://localhost:8000/docs    → Swagger UI
"""

import base64
import logging
import time
import threading
from typing import Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import sys
sys.path.insert(0, '.')
from pipeline.orchestrator import KYCPipeline, KYCSession, SessionState

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s"
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# App & CORS
# ---------------------------------------------------------------------------

app = FastAPI(
    title       = "YellowSense Liveness API",
    description = "Real-time liveness detection: passive texture analysis + active challenge (blink)",
    version     = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],   # tighten in production
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# ---------------------------------------------------------------------------
# Global pipeline — loaded once at startup
# ---------------------------------------------------------------------------

_pipeline: Optional[KYCPipeline] = None

# Session store: session_id → { session, created_at, last_active, final_result }
_sessions: Dict[str, dict] = {}
_sessions_lock = threading.Lock()

SESSION_TTL_SECONDS = 120   # sessions expire after 2 min of inactivity


@app.on_event("startup")
def startup():
    global _pipeline
    logger.info("Loading pipeline models…")
    _pipeline = KYCPipeline(use_passive_liveness=True)
    logger.info("Pipeline ready.")

    # Background thread to clean up expired sessions
    t = threading.Thread(target=_cleanup_loop, daemon=True)
    t.start()


@app.on_event("shutdown")
def shutdown():
    if _pipeline:
        _pipeline.close()


def _cleanup_loop():
    """Periodically remove sessions that have been idle too long."""
    while True:
        time.sleep(30)
        now = time.time()
        with _sessions_lock:
            expired = [
                sid for sid, s in _sessions.items()
                if now - s["last_active"] > SESSION_TTL_SECONDS
            ]
            for sid in expired:
                del _sessions[sid]
                logger.info(f"[cleanup] Expired session {sid[:8]}…")


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class StartSessionRequest(BaseModel):
    liveness_only: bool = True
    challenges: Optional[List[str]] = None   # None = random (currently only "blink")


class StartSessionResponse(BaseModel):
    session_id: str
    challenges: List[str]
    liveness_only: bool
    message: str


class FrameRequest(BaseModel):
    """
    Send one JPEG frame from the camera as a base64-encoded string.

    Browser canvas example:
        canvas.toBlob(blob => {
            blob.arrayBuffer().then(buf => {
                const b64 = btoa(String.fromCharCode(...new Uint8Array(buf)));
                fetch('/session/{id}/frame', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({ frame: b64 })
                });
            });
        }, 'image/jpeg', 0.8);
    """
    frame: str   # base64-encoded JPEG bytes


class ChallengeInfo(BaseModel):
    current: Optional[str]
    index: int
    total: int
    progress_pct: float
    landmarks_detected: bool
    ear: Optional[float] = None
    mar: Optional[float] = None


class FrameResponse(BaseModel):
    session_id:               str
    state:                    str          # RUNNING | PASSED | FAILED | ERROR
    face_detected:            bool
    instruction:              str          # human-readable text for the UI
    passive_score:            float
    passive_samples_collected: int
    passive_samples_needed:   int
    passive_label:            str          # "REAL" | "SPOOF?" | "scanning..."
    challenge:                Optional[ChallengeInfo]
    is_terminal:              bool
    final_verdict:            Optional[str]   # "LIVENESS PASSED" | "NOT LIVE — SPOOF DETECTED"
    failure_reason:           Optional[str]
    audit_log:                Optional[dict]


class ResultResponse(BaseModel):
    session_id:    str
    is_terminal:   bool
    final_verdict: Optional[str]
    failure_reason: Optional[str]
    passive_score: Optional[float]
    audit_log:     Optional[dict]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/session/start", response_model=StartSessionResponse)
def start_session(req: StartSessionRequest):
    """
    Create a new liveness session.
    Returns a session_id — use it in all subsequent /frame calls.
    """
    if _pipeline is None:
        raise HTTPException(503, "Pipeline not ready yet. Try again in a moment.")

    session: KYCSession = _pipeline.new_session(
        liveness_only = req.liveness_only,
        challenges    = req.challenges,
    )

    with _sessions_lock:
        _sessions[session.session_id] = {
            "session":      session,
            "created_at":   time.time(),
            "last_active":  time.time(),
            "final_result": None,
        }

    logger.info(f"New session: {session.session_id[:8]}…  liveness_only={req.liveness_only}")

    # Peek at which challenges were assigned (config-driven, currently ["blink"])
    from pipeline import config
    challenges = req.challenges or config.CHALLENGE_POOL[:config.NUM_CHALLENGES]

    return StartSessionResponse(
        session_id    = session.session_id,
        challenges    = challenges,
        liveness_only = req.liveness_only,
        message       = "Session created. POST frames to /session/{session_id}/frame",
    )


@app.post("/session/{session_id}/frame", response_model=FrameResponse)
def process_frame(session_id: str, req: FrameRequest):
    """
    Send one camera frame and get the current liveness state.

    Keep calling this in a loop (e.g. every 100-200 ms) until
    is_terminal=true, then read final_verdict.

    Frame must be a base64-encoded JPEG (RGB or BGR, any reasonable resolution).
    """
    with _sessions_lock:
        entry = _sessions.get(session_id)

    if entry is None:
        raise HTTPException(404, f"Session '{session_id}' not found or expired.")

    session: KYCSession = entry["session"]

    # If already terminal, return cached result
    if entry["final_result"] is not None:
        return entry["final_result"]

    # ── Decode base64 frame ──────────────────────────────────────────────────
    try:
        img_bytes = base64.b64decode(req.frame)
        nparr     = np.frombuffer(img_bytes, np.uint8)
        frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception as e:
        raise HTTPException(400, f"Could not decode frame: {e}")

    if frame_bgr is None:
        raise HTTPException(400, "Frame decoded to None — check your JPEG encoding.")

    # ── Process frame (CPU-bound, runs synchronously) ────────────────────────
    result = session.process_frame(frame_bgr)

    # ── Build passive label ──────────────────────────────────────────────────
    score   = result.passive_score or 0.0
    samples = result.passive_samples_collected
    if samples == 0:
        passive_label = "scanning..."
    elif score >= 0.80:
        passive_label = "REAL"
    else:
        passive_label = "SPOOF?" if samples > 3 else "scanning..."

    # ── Build challenge info ─────────────────────────────────────────────────
    challenge_info = None
    if result.active:
        ar = result.active
        challenge_info = ChallengeInfo(
            current            = ar.current_challenge,
            index              = ar.challenge_index,
            total              = ar.total_challenges,
            progress_pct       = ar.progress_pct,
            landmarks_detected = ar.landmarks_detected,
            ear                = ar.ear,
            mar                = ar.mar,
        )

    # ── Build audit log (only on terminal) ───────────────────────────────────
    audit_dict = None
    if result.is_terminal and result.audit_log:
        al = result.audit_log
        audit_dict = {
            "session_id":            al.session_id,
            "started_at":            al.started_at,
            "completed_at":          al.completed_at,
            "challenges_assigned":   al.challenges_assigned,
            "challenges_completed":  al.challenges_completed,
            "passive_score":         al.passive_score,
            "passive_passed":        al.passive_passed,
            "final_verdict":         al.final_verdict,
            "failure_reason":        al.failure_reason,
        }

    response = FrameResponse(
        session_id                = session_id,
        state                     = result.state.name,
        face_detected             = result.face_detected,
        instruction               = result.instruction,
        passive_score             = round(score, 4),
        passive_samples_collected = samples,
        passive_samples_needed    = result.passive_samples_needed,
        passive_label             = passive_label,
        challenge                 = challenge_info,
        is_terminal               = result.is_terminal,
        final_verdict             = result.final_verdict,
        failure_reason            = result.failure_reason,
        audit_log                 = audit_dict,
    )

    # ── Update session store ─────────────────────────────────────────────────
    with _sessions_lock:
        entry["last_active"] = time.time()
        if result.is_terminal:
            entry["final_result"] = response
            logger.info(
                f"[{session_id[:8]}] Terminal: {result.final_verdict}"
            )

    return response


@app.get("/session/{session_id}/result", response_model=ResultResponse)
def get_result(session_id: str):
    """
    Fetch the final verdict for a completed session.
    Returns 404 if not found, 202 if session is still running.
    """
    with _sessions_lock:
        entry = _sessions.get(session_id)

    if entry is None:
        raise HTTPException(404, "Session not found or expired.")

    if entry["final_result"] is None:
        raise HTTPException(202, "Session still running. Keep sending frames.")

    fr: FrameResponse = entry["final_result"]
    return ResultResponse(
        session_id     = session_id,
        is_terminal    = True,
        final_verdict  = fr.final_verdict,
        failure_reason = fr.failure_reason,
        passive_score  = fr.passive_score,
        audit_log      = fr.audit_log,
    )


@app.delete("/session/{session_id}")
def end_session(session_id: str):
    """Manually end and clean up a session."""
    with _sessions_lock:
        if session_id not in _sessions:
            raise HTTPException(404, "Session not found.")
        del _sessions[session_id]
    return {"message": f"Session {session_id} ended."}


@app.get("/health")
def health():
    """Health check — also shows how many sessions are active."""
    with _sessions_lock:
        active = len(_sessions)
    return {
        "status":          "ok",
        "sessions_active": active,
        "pipeline_ready":  _pipeline is not None,
    }


# ---------------------------------------------------------------------------
# Browser test page
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def browser_test_page():
    """
    Self-contained webcam test page.
    Open http://localhost:8000/ in any browser to test the API immediately.
    """
    return """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>YellowSense Liveness Test</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #111; color: #eee; font-family: 'Segoe UI', sans-serif;
         display: flex; flex-direction: column; align-items: center; padding: 20px; }
  h1 { margin: 16px 0 4px; font-size: 1.4rem; color: #7cf; }
  p.sub { color: #aaa; font-size: 0.85rem; margin-bottom: 16px; }

  #video { border-radius: 10px; border: 2px solid #333; width: 480px; max-width: 100%; }
  canvas { display: none; }

  #status-box {
    margin-top: 14px; width: 480px; max-width: 100%;
    background: #1e1e1e; border-radius: 10px; padding: 16px;
  }
  #instruction {
    font-size: 1.3rem; font-weight: bold; color: #fff;
    text-align: center; margin-bottom: 10px; min-height: 32px;
  }
  .bar-wrap { background: #333; border-radius: 4px; height: 10px; margin: 6px 0; }
  .bar { height: 10px; border-radius: 4px; transition: width 0.2s; }
  .bar.passive { background: #3a3; }
  .bar.passive.spoof { background: #c43; }
  .bar.challenge { background: #37b; }
  .label-row { display: flex; justify-content: space-between;
               font-size: 0.75rem; color: #aaa; margin-top: 2px; }

  #verdict {
    display: none; margin-top: 14px; padding: 18px; width: 480px;
    max-width: 100%; border-radius: 10px; text-align: center;
    font-size: 1.5rem; font-weight: bold;
  }
  #verdict.passed { background: #1a3d1a; color: #4f4; border: 2px solid #4f4; }
  #verdict.failed { background: #3d1a1a; color: #f44; border: 2px solid #f44; }
  #reason { font-size: 0.8rem; margin-top: 8px; color: #ccc; font-weight: normal; }
  #score-detail { font-size: 0.8rem; margin-top: 4px; color: #aaa; font-weight: normal; }

  button {
    margin-top: 14px; padding: 10px 28px; border: none; border-radius: 8px;
    cursor: pointer; font-size: 1rem; font-weight: bold;
  }
  #start-btn { background: #2a7; color: #fff; }
  #restart-btn { background: #37b; color: #fff; display: none; }
  #face-status { font-size: 0.75rem; margin-top: 6px; text-align: center; }
  .debug { font-size: 0.7rem; color: #777; text-align: center; margin-top: 4px; }
</style>
</head>
<body>
<h1>YellowSense Liveness Detection</h1>
<p class="sub">Passive Texture Analysis + Active Blink Challenge — REST API Demo</p>

<video id="video" autoplay playsinline muted></video>
<canvas id="canvas"></canvas>

<div id="status-box">
  <div id="instruction">Press Start to begin</div>
  <div id="face-status"></div>

  <div style="margin-top:10px">
    <div class="label-row"><span>Passive liveness score</span><span id="p-label">—</span></div>
    <div class="bar-wrap"><div class="bar passive" id="p-bar" style="width:0%"></div></div>
  </div>

  <div style="margin-top:8px">
    <div class="label-row"><span>Active challenge</span><span id="c-label">—</span></div>
    <div class="bar-wrap"><div class="bar challenge" id="c-bar" style="width:0%"></div></div>
  </div>

  <div class="debug" id="debug"></div>
</div>

<div id="verdict">
  <span id="verdict-text"></span>
  <div id="score-detail"></div>
  <div id="reason"></div>
</div>

<button id="start-btn" onclick="startSession()">Start Liveness Check</button>
<button id="restart-btn" onclick="restart()">Restart</button>

<script>
const API = '';   // same origin; change to 'http://your-server:8000' for remote
let sessionId = null;
let running   = false;
let intervalId = null;

async function startSession() {
  document.getElementById('start-btn').style.display = 'none';
  document.getElementById('verdict').style.display   = 'none';

  // Start camera
  const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' } });
  const video  = document.getElementById('video');
  video.srcObject = stream;
  await video.play();

  // Create session
  const res = await fetch(`${API}/session/start`, {
    method:  'POST',
    headers: { 'Content-Type': 'application/json' },
    body:    JSON.stringify({ liveness_only: true }),
  });
  const data = await res.json();
  sessionId  = data.session_id;
  running    = true;

  document.getElementById('instruction').textContent = 'Position your face in the camera';
  intervalId = setInterval(sendFrame, 150);   // ~7 fps — enough for liveness
}

async function sendFrame() {
  if (!running || !sessionId) return;

  const video  = document.getElementById('video');
  const canvas = document.getElementById('canvas');
  canvas.width  = video.videoWidth  || 640;
  canvas.height = video.videoHeight || 480;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0);

  // Encode as JPEG base64
  const b64 = canvas.toDataURL('image/jpeg', 0.8).split(',')[1];

  let data;
  try {
    const res = await fetch(`${API}/session/${sessionId}/frame`, {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ frame: b64 }),
    });
    data = await res.json();
  } catch (e) {
    console.error('Frame POST failed:', e);
    return;
  }

  // ── Update UI ─────────────────────────────────────────────────
  document.getElementById('instruction').textContent = data.instruction || '';

  // Face status
  const faceEl = document.getElementById('face-status');
  faceEl.textContent   = data.face_detected ? '✅ Face detected' : '❌ Face not found — move closer';
  faceEl.style.color   = data.face_detected ? '#4f4' : '#f84';

  // Passive bar
  const pPct = Math.min(data.passive_samples_collected / Math.max(data.passive_samples_needed, 1), 1) * 100;
  const pBar = document.getElementById('p-bar');
  pBar.style.width = pPct + '%';
  pBar.className   = 'bar passive' + (data.passive_label === 'SPOOF?' ? ' spoof' : '');
  document.getElementById('p-label').textContent =
    `${data.passive_label}  (${data.passive_score.toFixed(2)})  [${data.passive_samples_collected}/${data.passive_samples_needed}]`;

  // Challenge bar
  if (data.challenge) {
    const c = data.challenge;
    document.getElementById('c-bar').style.width = c.progress_pct + '%';
    document.getElementById('c-label').textContent =
      c.current ? `${c.current.toUpperCase()}  ${c.progress_pct.toFixed(0)}%` : 'Done!';

    const parts = [];
    if (c.ear != null) parts.push(`EAR=${c.ear.toFixed(3)}`);
    if (c.mar != null) parts.push(`MAR=${c.mar.toFixed(3)}`);
    document.getElementById('debug').textContent = parts.join('   ');
  }

  // ── Terminal ──────────────────────────────────────────────────
  if (data.is_terminal) {
    running = false;
    clearInterval(intervalId);

    const passed  = data.state === 'PASSED';
    const vBox    = document.getElementById('verdict');
    vBox.style.display = 'block';
    vBox.className     = passed ? 'passed' : 'failed';
    document.getElementById('verdict-text').textContent = data.final_verdict || (passed ? 'PASSED' : 'FAILED');
    document.getElementById('score-detail').textContent =
      `Passive score: ${data.passive_score.toFixed(2)} / 1.00  (threshold 0.80)`;
    document.getElementById('reason').textContent = data.failure_reason || '';
    document.getElementById('restart-btn').style.display = 'inline-block';
  }
}

function restart() {
  running = false;
  clearInterval(intervalId);
  sessionId = null;
  document.getElementById('verdict').style.display    = 'none';
  document.getElementById('restart-btn').style.display = 'none';
  document.getElementById('start-btn').style.display   = 'inline-block';
  document.getElementById('instruction').textContent   = 'Press Start to begin';
  document.getElementById('p-bar').style.width  = '0%';
  document.getElementById('c-bar').style.width  = '0%';
  document.getElementById('p-label').textContent = '—';
  document.getElementById('c-label').textContent = '—';
  document.getElementById('debug').textContent   = '';
  document.getElementById('face-status').textContent = '';
  // Stop camera
  const v = document.getElementById('video');
  if (v.srcObject) v.srcObject.getTracks().forEach(t => t.stop());
}
</script>
</body>
</html>
"""
