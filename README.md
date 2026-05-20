# YellowSense Liveness Detection

Real-time liveness detection pipeline that verifies whether a person in front of the camera is a **live human** or a **spoof attack** (printed photo, phone screen, replay video).

## How It Works

The system runs two layers of detection simultaneously:

**Layer 1 — Passive Liveness** analyses texture and colour patterns in each frame. A real face has micro-textures that photos and screens cannot replicate. This runs silently in the background — the user does nothing.

**Layer 2 — Active Liveness** asks the user to perform a random challenge (currently: blink). A printed photo or looped video cannot respond to a live instruction.

Both layers must pass for the session to be marked **LIVENESS PASSED**.

---

## Project Structure

```
YellowSense_liveness/
├── api.py                  ← FastAPI REST server (main entry point)
├── test_pipeline.py        ← Local webcam test (no server needed)
├── requirements.txt        ← Python dependencies
├── antispoof_engine/       ← Passive liveness engine
│   ├── src/                ← Inference code
│   └── resources/          ← Pretrained model weights (.pth)
└── pipeline/
    ├── config.py           ← All thresholds and constants
    ├── passive_liveness.py ← Passive liveness checker
    ├── active_liveness.py  ← Blink challenge engine (MediaPipe)
    ├── face_match.py       ← Face embedding and match (for KYC mode)
    └── orchestrator.py     ← Session state machine and coordinator
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Explorerbinita23/YellowSense_Liveness.git
cd YellowSense_Liveness
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** If you see a conflict between `opencv-python` and `opencv-contrib-python`, uninstall both and reinstall:
> ```bash
> pip uninstall opencv-python opencv-contrib-python opencv-python-headless -y
> pip install opencv-contrib-python>=4.9.0
> ```

---

## Running the Local Webcam Test

Use this to test directly on your machine with a webcam — no server needed.

```bash
python test_pipeline.py
```

**Controls:**
- `Q` — quit
- `R` — restart session with new challenge

**What you will see:**
- Green bounding box around your face
- Passive liveness bar filling up as frames are scanned
- Instruction banner: **"Please BLINK"**
- Final result: **LIVENESS PASSED** or **NOT LIVE — SPOOF DETECTED**

**Test a photo attack:**
Hold a printed photo or a phone photo in front of the camera. The passive liveness score will drop and the session will fail.

---

## Running the API Server

### Start the server

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

### Open the browser test page

Visit **http://localhost:8000/** in any browser. A full webcam liveness test page will load — click **Start Liveness Check** and follow the instructions.

### API docs (Swagger UI)

Visit **http://localhost:8000/docs** for the interactive API documentation.

---

## Sharing with Others via ngrok

By default the server is only accessible on your own machine. To share it publicly for testing:

### 1. Install ngrok

```bash
brew install ngrok
```

### 2. Add your authtoken

Sign up free at [ngrok.com](https://ngrok.com), then go to:
```
https://dashboard.ngrok.com/get-started/your-authtoken
```
Copy your authtoken and run:

```bash
ngrok config add-authtoken YOUR_AUTHTOKEN_HERE
```

### 3. Start the API (Terminal 1)

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

### 4. Start ngrok (Terminal 2)

```bash
ngrok http 8000
```

You will see a public URL like:
```
Forwarding   https://xxxx-xxxx.ngrok-free.app → localhost:8000
```

Share this URL with anyone. They open it in their browser and the liveness test page loads immediately — no installation needed on their side. Works on mobile browsers too.

---

## API Reference

### POST `/session/start`
Create a new liveness session.

**Request:**
```json
{
  "liveness_only": true
}
```

**Response:**
```json
{
  "session_id": "edd7114e-...",
  "challenges": ["blink"],
  "liveness_only": true,
  "message": "Session created. POST frames to /session/{session_id}/frame"
}
```

---

### POST `/session/{session_id}/frame`
Send one camera frame and get the current liveness state. Call this in a loop (~7 fps) until `is_terminal` is `true`.

**Request:**
```json
{
  "frame": "<base64 encoded JPEG string>"
}
```

**Response:**
```json
{
  "session_id": "edd7114e-...",
  "state": "RUNNING",
  "face_detected": true,
  "instruction": "Please BLINK",
  "passive_score": 0.82,
  "passive_samples_collected": 7,
  "passive_samples_needed": 10,
  "passive_label": "REAL",
  "challenge": {
    "current": "blink",
    "index": 0,
    "total": 1,
    "progress_pct": 0.0,
    "landmarks_detected": true,
    "ear": 0.312
  },
  "is_terminal": false,
  "final_verdict": null,
  "failure_reason": null,
  "audit_log": null
}
```

When `is_terminal` is `true`, `final_verdict` will be one of:
- `"LIVENESS PASSED"` — real live person confirmed
- `"NOT LIVE — SPOOF DETECTED"` — photo or video attack detected

---

### GET `/session/{session_id}/result`
Fetch the final verdict for a completed session.

---

### DELETE `/session/{session_id}`
Manually end and clean up a session.

---

### GET `/health`
Check server status.

**Response:**
```json
{
  "status": "ok",
  "sessions_active": 2,
  "pipeline_ready": true
}
```

---

## Browser / React Native Frame Example

```javascript
// Capture frame from video element and send to API
canvas.toBlob(blob => {
    blob.arrayBuffer().then(buf => {
        const b64 = btoa(String.fromCharCode(...new Uint8Array(buf)));
        fetch(`/session/${sessionId}/frame`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ frame: b64 })
        })
        .then(r => r.json())
        .then(data => {
            console.log(data.instruction);   // "Please BLINK"
            console.log(data.final_verdict); // "LIVENESS PASSED" when done
        });
    });
}, 'image/jpeg', 0.8);
```

---

## Tuning Thresholds

All detection thresholds are in `pipeline/config.py`. Adjust these based on your testing:

| Parameter | Default | Description |
|---|---|---|
| `PASSIVE_SCORE_THRESHOLD` | `0.80` | Minimum passive score to pass (0–1) |
| `PASSIVE_FRAME_SAMPLE_COUNT` | `10` | Frames sampled for passive check |
| `EAR_CLOSED_THRESHOLD` | `0.22` | Eye considered closed below this |
| `EAR_OPEN_THRESHOLD` | `0.27` | Eye considered open above this |
| `CHALLENGE_TIMEOUT_SECONDS` | `30` | Max time to complete challenges |

---

## Expected Results

| Scenario | Passive Score | Result |
|---|---|---|
| Real live person | ~0.85–0.95 | LIVENESS PASSED |
| Printed photo | ~0.10–0.30 | NOT LIVE — SPOOF DETECTED |
| Phone/tablet screen | ~0.15–0.35 | NOT LIVE — SPOOF DETECTED |
| Real person, eyes closed the whole time | ~0.85+ | Challenge timeout → FAILED |
