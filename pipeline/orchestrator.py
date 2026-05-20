"""
orchestrator.py
----------------
Main KYC pipeline coordinator.

Key fixes applied:
  1. One FaceAnalysis instance shared across face detection + face matching.
     (Previously loaded twice → ~200MB wasted RAM)
  2. Best-frame state (best_frame, best_score) lives in KYCSession,
     not FaceMatcher — concurrent users no longer corrupt each other.
  3. Challenge timeout enforced → FAILED state.
  4. SessionAuditLog captures full trail for regulatory compliance.

Session state machine:
  RUNNING  ← passive + active challenges happen in parallel
      ↓
  FACE_MATCHING
      ↓
  PASSED | FAILED

Per-frame flow:
  1. MediaPipe FaceLandmarker → landmarks (PRIMARY real-time detector)
  2. Derive face bbox from landmarks (cheaper + consistent with challenge detector)
  3. Run passive liveness every N frames using derived bbox
  4. Feed landmarks directly to active challenge tracker (no second detection)
  5. Update best-frame candidate (sharpness) locally in session
  6. On timeout → FAILED immediately
  7. On active done + passive done → FACE_MATCHING → InsightFace runs ONCE for embed → verdict
  8. Return PipelineFrameResult every frame

  Key architecture change: InsightFace no longer runs every frame.
  Previously InsightFace and MediaPipe ran independently — InsightFace could detect
  the face while MediaPipe returned None, causing challenges to never progress.
  Now MediaPipe is the single gate: if it sees the face, everything proceeds.
"""

import random
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import List, Optional, Tuple

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from . import config
from .passive_liveness import PassiveLivenessChecker, PassiveLivenessSession
from .active_liveness  import ActiveLivenessEngine, ActiveLivenessSession, FrameResult
from .face_match       import FaceMatcher, FaceMatchResult, preprocess_id_photo

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State enum
# ---------------------------------------------------------------------------

class SessionState(Enum):
    RUNNING       = auto()   # passive + active happening in parallel
    FACE_MATCHING = auto()
    PASSED        = auto()
    FAILED        = auto()
    ERROR         = auto()


# ---------------------------------------------------------------------------
# Audit log — stored permanently for compliance
# ---------------------------------------------------------------------------

@dataclass
class SessionAuditLog:
    """
    Full audit record of one KYC session.
    Store this in your database — required for RBI/KYC regulatory audit trail.
    """
    session_id:          str             # unique UUID per session
    started_at:          str             # ISO 8601 UTC timestamp
    completed_at:        str             # ISO 8601 UTC timestamp
    challenges_assigned: List[str]       # e.g. ["blink", "turn_left"]
    challenges_completed: List[str]      # which ones were actually completed
    passive_score:       Optional[float] # average passive liveness score (None if unavailable)
    passive_passed:      Optional[bool]
    face_match_similarity: Optional[float]
    face_match_threshold:  float
    face_match_passed:   Optional[bool]
    final_verdict:       str             # "PASSED" | "FAILED" | "ERROR"
    failure_reason:      Optional[str]


# ---------------------------------------------------------------------------
# Per-frame result (returned to caller every frame)
# ---------------------------------------------------------------------------

@dataclass
class PipelineFrameResult:
    """Everything the UI / API needs from a single processed frame."""
    state: SessionState

    # Face detection
    face_detected: bool
    face_bbox: Optional[Tuple[int, int, int, int]] = None   # (x1, y1, x2, y2)

    # Mode
    liveness_only: bool = False

    # Passive liveness
    passive_score: Optional[float] = None
    passive_samples_collected: int = 0
    passive_samples_needed: int    = config.PASSIVE_FRAME_SAMPLE_COUNT

    # Active challenges
    active: Optional[FrameResult] = None

    # Final results (only set when state is PASSED or FAILED)
    passive_passed:  Optional[bool] = None
    active_passed:   Optional[bool] = None
    face_match:      Optional[FaceMatchResult] = None
    final_verdict:   Optional[str] = None
    failure_reason:  Optional[str] = None
    audit_log:       Optional[SessionAuditLog] = None  # set on terminal frame

    @property
    def is_terminal(self) -> bool:
        return self.state in (
            SessionState.PASSED,
            SessionState.FAILED,
            SessionState.ERROR,
        )

    @property
    def instruction(self) -> str:
        if self.state == SessionState.PASSED:
            return "LIVENESS PASSED" if self.liveness_only else "KYC PASSED"
        if self.state == SessionState.FAILED:
            return "NOT LIVE" if self.liveness_only else "KYC FAILED"
        if self.state == SessionState.ERROR:
            return "Error - please retry"
        if self.state == SessionState.FACE_MATCHING:
            return "Verifying identity..."
        # RUNNING state — show challenge even if face not detected
        if self.active and self.active.current_challenge:
            prefix = "" if self.face_detected else "Find face | "
            return prefix + self.active.instruction_text
        if not self.face_detected:
            return "Position your face in the camera"
        return ""


# ---------------------------------------------------------------------------
# KYCSession — one per user, owns all mutable session state
# ---------------------------------------------------------------------------

class KYCSession:
    """
    Stateful session for one user's KYC verification.
    ALL mutable state lives here — FaceMatcher is now stateless.

    liveness_only=True: skips face match entirely.
      PASSED = passive liveness passed + all active challenges done
      FAILED = spoof detected by passive engine OR challenge timeout
    """

    def __init__(
        self,
        session_id:      str,
        id_photo_bgr:    np.ndarray,
        challenges:      List[str],
        face_app:        FaceAnalysis,         # shared, read-only
        passive_checker,                        # PassiveLivenessChecker or _DummyPassiveChecker
        active_engine:   ActiveLivenessEngine,  # shared, stateless MediaPipe engine
        face_matcher:    FaceMatcher,           # shared, stateless embedding comparator
        liveness_only:   bool = False,          # skip face match, verdict on liveness alone
    ):
        self._session_id   = session_id
        self._id_photo     = preprocess_id_photo(id_photo_bgr)
        self._face_app     = face_app
        self._face_matcher = face_matcher
        self._challenges   = challenges
        self._liveness_only = liveness_only
        self._started_at   = datetime.now(timezone.utc).isoformat()

        # Sub-sessions
        self._passive_session = PassiveLivenessSession(passive_checker)
        self._active_session  = active_engine.new_session(challenges)
        self._active_engine   = active_engine

        self._state       = SessionState.RUNNING
        self._frame_count = 0
        self._passive_sample_every = 3   # run passive check every 3rd frame

        # Passive verdict
        self._passive_done   = False
        self._passive_passed = False
        self._passive_avg    = 0.0

        # ── Best-frame state lives HERE, not in FaceMatcher ──────────────
        # This is the fix: each session tracks its own best frame independently
        # so concurrent users never touch each other's data.
        self._best_frame: Optional[np.ndarray] = None
        self._best_score: float = -1.0

        # Final results
        self._face_match_result: Optional[FaceMatchResult] = None
        self._failure_reason:    Optional[str] = None
        self._audit_log:         Optional[SessionAuditLog] = None

        logger.info(f"[{session_id}] KYCSession started. Challenges: {challenges}")

    # ------------------------------------------------------------------ #
    # Main entry point — called every frame
    # ------------------------------------------------------------------ #

    def process_frame(self, frame_bgr: np.ndarray) -> PipelineFrameResult:
        """Process one video frame. Call in a loop until result.is_terminal."""
        self._frame_count += 1

        if self._state in (SessionState.PASSED, SessionState.FAILED, SessionState.ERROR):
            return self._terminal_result()

        # ── 1. MediaPipe landmarks (PRIMARY real-time detector) ──────────
        # Architecture change: MediaPipe is now the single real-time face detector.
        # If MediaPipe sees the face → we get landmarks (challenges) AND bbox
        # (passive liveness). InsightFace ONLY runs once at match time.
        #
        # Why: InsightFace and MediaPipe ran independently before. InsightFace
        # detected the face but MediaPipe silently returned None, so challenges
        # never progressed. Now a single detector gates everything.
        landmarks = self._active_engine.get_landmarks(frame_bgr)
        face_bbox = _bbox_from_landmarks(landmarks, frame_bgr.shape[:2]) if landmarks else None
        det_conf  = 1.0 if face_bbox is not None else 0.0   # binary confidence from MediaPipe

        # ── 2. Passive liveness (sampled, only when face visible) ────────
        passive_score = None
        if (face_bbox is not None
                and not self._passive_done
                and self._frame_count % self._passive_sample_every == 0):

            passive_score = self._passive_session.add_frame(frame_bgr, face_bbox)

            if self._passive_session.sample_count >= config.PASSIVE_FRAME_SAMPLE_COUNT:
                self._passive_passed, self._passive_avg = self._passive_session.verdict()
                self._passive_done = True
                logger.info(
                    f"[{self._session_id}] Passive done: "
                    f"passed={self._passive_passed} score={self._passive_avg:.3f}"
                )

        # ── 3. Active liveness ────────────────────────────────────────────
        # landmarks already computed above — pass directly, no second detection
        active_result = self._active_session.process_frame(frame_bgr, landmarks)

        # ── 4. Update best-frame (session-local, no shared state) ────────
        if face_bbox is not None:
            self._update_best_frame(frame_bgr, det_conf)

        # ── 5. Timeout → FAILED ──────────────────────────────────────────
        if self._state == SessionState.RUNNING and active_result.timed_out:
            self._state = SessionState.FAILED
            self._failure_reason = (
                f"Challenge timed out — not completed within "
                f"{config.CHALLENGE_TIMEOUT_SECONDS}s."
            )
            self._finalise_audit()

        # ── 6. All checks done → verdict ─────────────────────────────────
        elif (self._state == SessionState.RUNNING
                and self._active_session.all_done
                and self._passive_done):
            if self._liveness_only:
                # Liveness-only mode: no face match needed
                self._run_liveness_verdict()
            else:
                self._state = SessionState.FACE_MATCHING
                self._run_face_match()
            self._finalise_audit()

        # ── 7. Return per-frame result ────────────────────────────────────
        return PipelineFrameResult(
            state                     = self._state,
            face_detected             = face_bbox is not None,
            face_bbox                 = face_bbox,
            liveness_only             = self._liveness_only,
            passive_score             = passive_score or self._passive_session.average_score,
            passive_samples_collected = self._passive_session.sample_count,
            passive_samples_needed    = config.PASSIVE_FRAME_SAMPLE_COUNT,
            active                    = active_result,
            passive_passed            = self._passive_passed if self._passive_done else None,
            active_passed             = self._active_session.all_done or None,
            face_match                = self._face_match_result,
            final_verdict             = self._final_verdict_str(),
            failure_reason            = self._failure_reason,
            audit_log                 = self._audit_log if self.is_terminal else None,
        )

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def is_terminal(self) -> bool:
        return self._state in (
            SessionState.PASSED, SessionState.FAILED, SessionState.ERROR
        )

    # ------------------------------------------------------------------ #
    # Best-frame selection (session-local)
    # ------------------------------------------------------------------ #

    def _update_best_frame(self, frame_bgr: np.ndarray, det_conf: float):
        """
        Rank frames by sharpness × detection confidence.
        Stores the best candidate locally — never touches shared FaceMatcher state.
        """
        sharpness = _laplacian_sharpness(frame_bgr)
        if sharpness < config.MIN_SHARPNESS_SCORE:
            return  # too blurry

        score = sharpness * det_conf
        if score > self._best_score:
            self._best_score = score
            self._best_frame = frame_bgr.copy()

    # ------------------------------------------------------------------ #
    # Face match + verdict
    # ------------------------------------------------------------------ #

    def _run_liveness_verdict(self):
        """
        Liveness-only verdict — no face match.
        Passes if passive check passed AND all active challenges done.
        Fails if passive score is too low (photo/video attack detected).
        """
        if self._passive_passed:
            self._state = SessionState.PASSED
            logger.info(
                f"[{self._session_id}] LIVENESS PASSED — "
                f"passive={self._passive_avg:.3f}, all challenges complete."
            )
        else:
            self._state = SessionState.FAILED
            self._failure_reason = (
                f"Spoof detected — passive score {self._passive_avg:.2f} "
                f"below threshold {config.PASSIVE_SCORE_THRESHOLD}. "
                f"Photo or video attack suspected."
            )
            logger.warning(
                f"[{self._session_id}] NOT LIVE — {self._failure_reason}"
            )

    def _run_face_match(self):
        if self._best_frame is None:
            self._state = SessionState.FAILED
            self._failure_reason = "No usable frame captured during liveness."
            return

        logger.info(f"[{self._session_id}] Running face match...")
        result = self._face_matcher.match(self._best_frame, self._id_photo)
        self._face_match_result = result

        if not self._passive_passed:
            self._state = SessionState.FAILED
            self._failure_reason = (
                f"Passive liveness failed "
                f"(score={self._passive_avg:.2f}, threshold={config.PASSIVE_SCORE_THRESHOLD})"
            )
        elif not result.live_face_detected:
            self._state = SessionState.FAILED
            self._failure_reason = "No face detected in captured live frame."
        elif not result.id_face_detected:
            self._state = SessionState.FAILED
            self._failure_reason = "No face detected in ID photo. Check image quality."
        elif not result.passed:
            self._state = SessionState.FAILED
            self._failure_reason = (
                f"Face does not match ID "
                f"(similarity={result.similarity:.2f}, threshold={result.threshold})"
            )
        else:
            self._state = SessionState.PASSED

        logger.info(
            f"[{self._session_id}] Verdict: {self._state.name}. "
            f"Reason: {self._failure_reason or 'all checks passed'}"
        )

    # ------------------------------------------------------------------ #
    # Audit log
    # ------------------------------------------------------------------ #

    def _finalise_audit(self):
        """Build the immutable audit record. Called once on terminal state."""
        fm = self._face_match_result
        self._audit_log = SessionAuditLog(
            session_id            = self._session_id,
            started_at            = self._started_at,
            completed_at          = datetime.now(timezone.utc).isoformat(),
            challenges_assigned   = list(self._challenges),
            challenges_completed  = list(self._active_session.completed_challenges),
            passive_score         = round(self._passive_avg, 4) if self._passive_done else None,
            passive_passed        = self._passive_passed if self._passive_done else None,
            face_match_similarity = fm.similarity if fm else None,
            face_match_threshold  = config.FACE_MATCH_THRESHOLD,
            face_match_passed     = fm.passed if fm else None,
            final_verdict         = self._final_verdict_str() or "ERROR",
            failure_reason        = self._failure_reason,
        )
        logger.info(f"[{self._session_id}] Audit log finalised: {self._audit_log}")

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _final_verdict_str(self) -> Optional[str]:
        if self._state == SessionState.PASSED:
            return "LIVENESS PASSED" if self._liveness_only else "KYC PASSED"
        if self._state == SessionState.FAILED:
            return "NOT LIVE — SPOOF DETECTED" if self._liveness_only else "KYC FAILED"
        return None

    def _terminal_result(self) -> PipelineFrameResult:
        return PipelineFrameResult(
            state          = self._state,
            face_detected  = False,
            liveness_only  = self._liveness_only,
            passive_passed = self._passive_passed if self._passive_done else None,
            active_passed  = self._active_session.all_done,
            face_match     = self._face_match_result,
            final_verdict  = self._final_verdict_str(),
            failure_reason = self._failure_reason,
            audit_log      = self._audit_log,
        )


# ---------------------------------------------------------------------------
# KYCPipeline — singleton, owns ONE FaceAnalysis shared everywhere
# ---------------------------------------------------------------------------

class KYCPipeline:
    """
    Top-level singleton. Load once at startup, reuse for all users.

    ONE FaceAnalysis instance is created here and shared with both the
    face detector (in KYCSession.process_frame) and FaceMatcher.
    This halves model memory usage vs. the previous design.

    Example:
        pipeline = KYCPipeline()
        session  = pipeline.new_session(id_photo_bgr)
        while True:
            frame = capture()
            result = session.process_frame(frame)
            if result.is_terminal:
                store_to_db(result.audit_log)
                print(result.final_verdict)
                break
    """

    def __init__(
        self,
        use_passive_liveness: bool = True,
        gpu_device_id: int = 0,
    ):
        logger.info("Loading KYC pipeline models...")

        # ── Single shared FaceAnalysis ────────────────────────────────────
        # Used for face detection (bbox) in KYCSession AND
        # for embedding extraction in FaceMatcher.
        # Previously these were two separate loads — now one.
        self._face_app = FaceAnalysis(
            name      = config.INSIGHTFACE_MODEL,
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'],
        )
        self._face_app.prepare(ctx_id=gpu_device_id, det_size=(320, 320))
        # Lower detection threshold: default 0.5 misses faces near edges / dim lighting.
        # 0.35 catches more real faces; false positives are filtered by embedding quality.
        self._face_app.det_model.det_thresh = 0.35

        # ── Passive liveness ──────────────────────────────────────────────
        self._passive_checker = None
        if use_passive_liveness:
            try:
                self._passive_checker = PassiveLivenessChecker(device_id=gpu_device_id)
            except RuntimeError as e:
                logger.error(
                    f"Passive liveness unavailable: {e}\n"
                    "Falling back to active + face match only."
                )

        # ── Active liveness engine (MediaPipe, stateless across sessions) ─
        self._active_engine = ActiveLivenessEngine()

        # ── FaceMatcher — stateless, receives shared face_app ────────────
        self._face_matcher = FaceMatcher(face_app=self._face_app)

        logger.info("KYC pipeline ready.")

    def new_session(
        self,
        id_photo_bgr: Optional[np.ndarray] = None,
        challenges: Optional[List[str]] = None,
        liveness_only: bool = False,
    ) -> KYCSession:
        """
        Create a new KYC session for one user.

        Args:
            id_photo_bgr:  BGR image of the government ID. Required when
                           liveness_only=False.
            challenges:    Override challenge list. If None, randomly picks
                           NUM_CHALLENGES from CHALLENGE_POOL.
            liveness_only: If True, skips face match. Verdict is based solely
                           on passive liveness score + active challenges.
                           Use this when you only want to verify "is this a real
                           live person?" without comparing against an ID photo.

        Returns:
            KYCSession — call .process_frame(frame) in a loop.
        """
        if challenges is None:
            challenges = random.sample(config.CHALLENGE_POOL, config.NUM_CHALLENGES)

        passive_checker = self._passive_checker or _DummyPassiveChecker()

        # Provide a blank placeholder if no ID photo (liveness_only mode)
        if id_photo_bgr is None:
            id_photo_bgr = np.zeros((100, 100, 3), dtype=np.uint8)

        return KYCSession(
            session_id      = str(uuid.uuid4()),
            id_photo_bgr    = id_photo_bgr,
            challenges      = challenges,
            face_app        = self._face_app,
            passive_checker = passive_checker,
            active_engine   = self._active_engine,
            face_matcher    = self._face_matcher,
            liveness_only   = liveness_only,
        )

    def close(self):
        """Release MediaPipe resources."""
        self._active_engine.close()


# ---------------------------------------------------------------------------
# Dummy passive checker — fallback when passive engine not set up
# ---------------------------------------------------------------------------

class _DummyPassiveChecker:
    """
    Always returns score=1.0 (real). Used in dev/testing.
    Does NOT inherit from PassiveLivenessChecker (avoids __init__ error).
    """
    def __init__(self):
        logger.warning(
            "Running WITHOUT passive liveness (engine not set up). "
            "Active challenges + face match only. Not suitable for production."
        )

    def check(self, frame_bgr, bbox):
        return 1.0, "real"


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _laplacian_sharpness(image_bgr: np.ndarray) -> float:
    """Variance of Laplacian — higher = sharper image."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _bbox_from_landmarks(
    landmarks,
    frame_shape: Tuple[int, int],
    pad: int = 30,
) -> Tuple[int, int, int, int]:
    """
    Derive a face bounding box from MediaPipe NormalizedLandmark list.

    Instead of running InsightFace detection every frame (expensive, and
    independent from MediaPipe so they could disagree), we compute the bbox
    directly from the 478 landmarks MediaPipe already found.

    Args:
        landmarks:   list of NormalizedLandmark (.x, .y in [0,1])
        frame_shape: (height, width) of the frame
        pad:         pixel padding around the tight landmark bounds

    Returns:
        (x1, y1, x2, y2) bounding box, clamped to frame edges.
    """
    h, w = frame_shape
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    x1 = max(0, int(min(xs)) - pad)
    y1 = max(0, int(min(ys)) - pad)
    x2 = min(w, int(max(xs)) + pad)
    y2 = min(h, int(max(ys)) + pad)
    return (x1, y1, x2, y2)
