"""
test_pipeline.py
-----------------
Webcam liveness detection test for the KYC pipeline.

Run (liveness only — default):
    python test_pipeline.py

Run (full KYC with ID photo):
    python test_pipeline.py --id path/to/id_photo.jpg

Controls:
    Q — quit
    R — restart session (new random challenges)

What you'll see on screen:
    - Live camera feed with face bounding box
    - Current challenge instruction (e.g. "Please BLINK")
    - Passive liveness score bar (updates every 3 frames)
    - Active challenge progress bar
    - EAR / MAR / smile ratio / head offset debug values
    - Final result:
        LIVENESS PASSED  — real live person confirmed
        NOT LIVE         — photo / video attack detected
        KYC PASSED/FAILED — (when --id provided)
"""

import argparse
import logging
import sys
import cv2
import numpy as np

sys.path.insert(0, '.')

from pipeline.orchestrator import KYCPipeline, SessionState

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s"
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Colors & font
# ---------------------------------------------------------------------------

FONT   = cv2.FONT_HERSHEY_SIMPLEX
GREEN  = (50, 205, 50)
RED    = (0, 60, 220)
ORANGE = (0, 165, 255)
WHITE  = (255, 255, 255)
DARK   = (30, 30, 30)
YELLOW = (0, 215, 255)
CYAN   = (255, 220, 0)


# ---------------------------------------------------------------------------
# Overlay drawing
# ---------------------------------------------------------------------------

def draw_overlay(frame: np.ndarray, result) -> np.ndarray:
    h, w = frame.shape[:2]

    # ── Face bounding box ───────────────────────────────────────────────────
    if result.face_bbox is not None:
        x1, y1, x2, y2 = result.face_bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
    elif not result.is_terminal:
        # Red oval guide: tells user where to place face
        cx, cy = w // 2, h // 2 - 40
        cv2.ellipse(frame, (cx, cy), (120, 160), 0, 0, 360, RED, 2)
        cv2.putText(frame, "Move closer / face the camera",
                    (_center_x(frame, "Move closer / face the camera", 0.5), cy + 190),
                    FONT, 0.5, ORANGE, 1)

    # ── Top instruction banner ──────────────────────────────────────────────
    banner_color = _state_color(result.state)
    cv2.rectangle(frame, (0, 0), (w, 56), DARK, -1)
    cv2.putText(frame, result.instruction, (12, 38), FONT, 0.85, banner_color, 2)

    # ── Face detected status ────────────────────────────────────────────────
    if not result.is_terminal:
        face_status = "Face: DETECTED" if result.face_detected else "Face: NOT FOUND"
        face_color  = GREEN if result.face_detected else RED
        cv2.putText(frame, face_status, (12, 60), FONT, 0.40, face_color, 1)

    # ── Passive liveness bar ────────────────────────────────────────────────
    if not result.is_terminal:
        score   = result.passive_score or 0.0
        samples = result.passive_samples_collected
        needed  = result.passive_samples_needed
        pct     = min(samples / max(needed, 1), 1.0)
        bar_w   = int((w - 24) * pct)
        p_color = GREEN if (result.passive_passed or score >= 0.80) else ORANGE
        cv2.rectangle(frame, (12, 70), (w - 12, 84), (60, 60, 60), -1)
        cv2.rectangle(frame, (12, 70), (12 + bar_w, 84), p_color, -1)
        label   = "REAL" if score >= 0.80 else ("SPOOF?" if samples > 3 else "scanning...")
        cv2.putText(frame,
                    f"Passive liveness: {score:.2f}  [{samples}/{needed}]  {label}",
                    (12, 81), FONT, 0.38, WHITE, 1)

    # ── Active challenge progress bar ───────────────────────────────────────
    if result.active and not result.is_terminal:
        ar       = result.active
        done_pct = ar.progress_pct / 100.0
        bar_w2   = int((w - 24) * done_pct)
        cv2.rectangle(frame, (12, 90), (w - 12, 104), (60, 60, 60), -1)
        cv2.rectangle(frame, (12, 90), (12 + bar_w2, 104), CYAN, -1)
        cv2.putText(frame,
                    f"Challenge {ar.challenge_index + 1}/{ar.total_challenges}: "
                    f"{ar.current_challenge or 'done'}",
                    (12, 101), FONT, 0.38, WHITE, 1)

        # Debug metrics (bottom of frame, small text)
        debug = []
        if ar.ear         is not None: debug.append(f"EAR={ar.ear:.3f}")
        if ar.mar         is not None: debug.append(f"MAR={ar.mar:.3f}")
        if ar.smile_ratio is not None: debug.append(f"Smile={ar.smile_ratio:.3f}")
        if ar.head_offset is not None: debug.append(f"Head={ar.head_offset:+.3f}")
        if debug:
            cv2.putText(frame, "  ".join(debug),
                        (12, h - 12), FONT, 0.38, YELLOW, 1)

    # ── Terminal verdict ─────────────────────────────────────────────────────
    if result.is_terminal:
        verdict   = result.final_verdict or "ERROR"
        is_passed = result.state == SessionState.PASSED
        v_color   = GREEN if is_passed else RED

        cv2.rectangle(frame, (0, h // 2 - 90), (w, h // 2 + 110), DARK, -1)
        cv2.putText(frame, verdict,
                    (_center_x(frame, verdict, 1.4), h // 2 + 5),
                    FONT, 1.4, v_color, 3)

        # Passive score summary
        if result.passive_score is not None:
            ps_text = f"Passive score: {result.passive_score:.2f}  (threshold: 0.80)"
            cv2.putText(frame, ps_text,
                        (_center_x(frame, ps_text, 0.5), h // 2 + 40),
                        FONT, 0.5, WHITE, 1)

        # Face match similarity (full KYC mode only)
        if result.face_match:
            sim_text = f"Face similarity: {result.face_match.similarity_pct:.1f}%"
            cv2.putText(frame, sim_text,
                        (_center_x(frame, sim_text, 0.5), h // 2 + 60),
                        FONT, 0.5, WHITE, 1)

        # Failure reason
        if result.failure_reason:
            reason = result.failure_reason
            cv2.putText(frame, reason[:68],
                        (12, h // 2 + 75), FONT, 0.38, ORANGE, 1)
            if len(reason) > 68:
                cv2.putText(frame, reason[68:136],
                            (12, h // 2 + 92), FONT, 0.38, ORANGE, 1)

        # Session ID (for audit)
        if result.audit_log:
            cv2.putText(frame,
                        f"Session: {result.audit_log.session_id[:16]}...",
                        (12, h // 2 + 105), FONT, 0.34, (150, 150, 150), 1)

    # ── Key hints ─────────────────────────────────────────────────────────────
    cv2.putText(frame, "Q=quit  R=restart", (w - 180, h - 10),
                FONT, 0.38, (150, 150, 150), 1)

    return frame


def _state_color(state: SessionState):
    return {
        SessionState.PASSED:  GREEN,
        SessionState.FAILED:  RED,
        SessionState.ERROR:   RED,
        SessionState.RUNNING: WHITE,
    }.get(state, WHITE)


def _center_x(frame, text: str, scale: float) -> int:
    w = frame.shape[1]
    thickness = max(1, int(scale * 1.5))
    (text_w, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
    return max(0, (w - text_w) // 2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Liveness detection — webcam test")
    parser.add_argument(
        "--id", required=False, default=None,
        help="Path to ID photo (optional). Omit to run liveness-only mode."
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Camera index (default 0 = built-in webcam)"
    )
    parser.add_argument(
        "--no-passive", action="store_true",
        help="Disable passive liveness (for testing without the engine)"
    )
    parser.add_argument(
        "--challenges", nargs="+",
        choices=["blink", "smile", "turn_left", "turn_right", "open_mouth"],
        help="Override challenges (default: 2 random from pool)"
    )
    args = parser.parse_args()

    liveness_only = args.id is None

    # ── Load ID photo (if provided) ──────────────────────────────────────────
    id_photo = None
    if args.id:
        id_photo = cv2.imread(args.id)
        if id_photo is None:
            logger.error(f"Cannot read ID photo: {args.id}")
            sys.exit(1)
        logger.info(f"ID photo loaded: {args.id}  shape={id_photo.shape}")
    else:
        logger.info("Liveness-only mode (no --id). No face match will run.")

    # ── Build pipeline ────────────────────────────────────────────────────────
    logger.info("Loading pipeline models (first run may take ~30s)...")
    pipeline = KYCPipeline(use_passive_liveness=not args.no_passive)

    # ── Open webcam ───────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        logger.error(f"Cannot open camera index {args.camera}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    def start_session():
        return pipeline.new_session(
            id_photo_bgr  = id_photo,
            challenges    = args.challenges,
            liveness_only = liveness_only,
        )

    session = start_session()
    mode_label = "LIVENESS ONLY" if liveness_only else "FULL KYC"
    logger.info(f"Session started — mode: {mode_label}. Follow on-screen instructions.")

    while True:
        ret, frame = cap.read()
        if not ret:
            logger.error("Camera read failed.")
            break

        frame  = cv2.flip(frame, 1)   # mirror = selfie feel
        result = session.process_frame(frame)
        draw_overlay(frame, result)

        cv2.imshow(f"Liveness Detection  [{mode_label}]", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            logger.info("Restarting session...")
            session = start_session()

    cap.release()
    cv2.destroyAllWindows()
    pipeline.close()
    logger.info("Done.")


if __name__ == "__main__":
    main()
