"""
active_liveness.py
-------------------
Challenge-response liveness engine powered by MediaPipe Face Mesh.

Supported challenges:
  blink       — detect eye close→open cycle using Eye Aspect Ratio (EAR)
  smile       — detect mouth widening using mouth-width / face-width ratio
  turn_left   — detect nose shifting left relative to eye midpoint
  turn_right  — detect nose shifting right relative to eye midpoint
  open_mouth  — detect jaw drop using Mouth Aspect Ratio (MAR)

Why this is hard to spoof:
  Challenges are randomised per session. A photo or looped video cannot respond
  to a random instruction (e.g. "smile then turn right") in real time.

How to use:
    engine = ActiveLivenessEngine()
    session = engine.new_session(["blink", "smile"])

    for frame in video_stream:
        result = session.process_frame(frame)
        print(result.current_challenge, result.progress_pct)
        if result.all_done:
            break
"""

import os
import time
import logging
import urllib.request
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as _mp_python
from mediapipe.tasks.python import vision as _mp_vision
import numpy as np

from . import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class FrameResult:
    """Result returned for every processed frame."""
    current_challenge: Optional[str]   # e.g. "blink", or None if all done
    challenge_index: int               # 0-based index of current challenge
    total_challenges: int
    challenge_completed: bool          # True if THIS frame completed the challenge
    all_done: bool                     # True if ALL challenges are done
    landmarks_detected: bool
    timed_out: bool = False            # True if challenge window expired
    ear: Optional[float] = None        # Eye Aspect Ratio (both eyes averaged)
    mar: Optional[float] = None        # Mouth Aspect Ratio
    smile_ratio: Optional[float] = None
    head_offset: Optional[float] = None  # nose offset ratio for head turn

    @property
    def progress_pct(self) -> float:
        """Percentage of challenges completed (0–100)."""
        done = self.challenge_index if not self.all_done else self.total_challenges
        return round(done / max(self.total_challenges, 1) * 100, 1)

    @property
    def instruction_text(self) -> str:
        """Human-readable instruction to display on screen."""
        prompts = {
            "blink":      "Please BLINK",
            "smile":      "Please SMILE",
            "turn_left":  "Turn your head LEFT",
            "turn_right": "Turn your head RIGHT",
            "open_mouth": "Open your MOUTH",
        }
        if self.all_done:
            return "All challenges complete!"
        if self.current_challenge:
            return prompts.get(self.current_challenge, self.current_challenge)
        return ""


# ---------------------------------------------------------------------------
# ChallengeTracker — one instance per challenge
# ---------------------------------------------------------------------------

class _ChallengeTracker:
    """
    Internal state machine for a single challenge.
    Subclassed per challenge type.
    """

    def __init__(self, name: str, confirm_frames: int):
        self.name = name
        self._confirm_frames = confirm_frames
        self._confirm_count  = 0
        self._completed      = False

    @property
    def completed(self) -> bool:
        return self._completed

    def update(self, landmarks, frame_shape: Tuple[int, int]) -> bool:
        """
        Feed landmarks for one frame.
        Returns True the moment the challenge transitions to completed.
        """
        raise NotImplementedError

    def _accumulate(self, condition: bool) -> bool:
        """
        Count consecutive frames where `condition` is True.
        Complete when count reaches threshold.
        """
        if condition:
            self._confirm_count += 1
        else:
            self._confirm_count = 0   # reset on break

        if self._confirm_count >= self._confirm_frames and not self._completed:
            self._completed = True
            return True
        return False


# ---------------------------------------------------------------------------
# Per-challenge implementations
# ---------------------------------------------------------------------------

class _BlinkTracker(_ChallengeTracker):
    """
    Blink = EAR drops below CLOSED threshold for N frames, then rises again.
    Two-phase: OPEN → CLOSED → OPEN (one complete blink).
    """

    def __init__(self):
        super().__init__("blink", config.BLINK_MIN_CLOSED_FRAMES)
        self._phase = "waiting_close"   # waiting_close → waiting_open → done

    def update(self, landmarks, frame_shape) -> bool:
        if self._completed:
            return False

        ear = _compute_ear(landmarks, frame_shape)

        if self._phase == "waiting_close":
            if ear < config.EAR_CLOSED_THRESHOLD:
                self._confirm_count += 1
                if self._confirm_count >= self._confirm_frames:
                    self._phase = "waiting_open"
                    self._confirm_count = 0
            else:
                self._confirm_count = 0

        elif self._phase == "waiting_open":
            if ear > config.EAR_OPEN_THRESHOLD:
                self._completed = True
                return True

        return False


class _SmileTracker(_ChallengeTracker):
    def __init__(self):
        super().__init__("smile", config.SMILE_CONFIRM_FRAMES)

    def update(self, landmarks, frame_shape) -> bool:
        if self._completed:
            return False

        ratio = _compute_smile_ratio(landmarks, frame_shape)
        mar   = _compute_mar(landmarks, frame_shape)

        # Smile  = mouth widens (high ratio) AND stays mostly closed (low MAR)
        # Yawn   = mouth widens AND opens wide (high MAR) → rejected here
        # Open mouth challenge uses high MAR separately
        triggered = (
            ratio > config.SMILE_RATIO_THRESHOLD and
            mar   < config.MAR_OPEN_THRESHOLD * 0.6   # not yawning/gaping
        )
        return self._accumulate(triggered)


class _HeadTurnTracker(_ChallengeTracker):
    def __init__(self, direction: str):
        super().__init__(f"turn_{direction}", 4)
        self._direction = direction   # "left" or "right"

    def update(self, landmarks, frame_shape) -> bool:
        if self._completed:
            return False

        offset = _compute_head_offset(landmarks, frame_shape)
        if self._direction == "left":
            triggered = offset < -config.HEAD_TURN_THRESHOLD
        else:
            triggered = offset >  config.HEAD_TURN_THRESHOLD

        return self._accumulate(triggered)


class _OpenMouthTracker(_ChallengeTracker):
    def __init__(self):
        super().__init__("open_mouth", config.MAR_CONFIRM_FRAMES)

    def update(self, landmarks, frame_shape) -> bool:
        if self._completed:
            return False

        mar = _compute_mar(landmarks, frame_shape)
        return self._accumulate(mar > config.MAR_OPEN_THRESHOLD)


def _build_tracker(challenge: str) -> _ChallengeTracker:
    mapping = {
        "blink":      _BlinkTracker,
        "smile":      _SmileTracker,
        "turn_left":  lambda: _HeadTurnTracker("left"),
        "turn_right": lambda: _HeadTurnTracker("right"),
        "open_mouth": _OpenMouthTracker,
    }
    factory = mapping.get(challenge)
    if factory is None:
        raise ValueError(f"Unknown challenge: '{challenge}'. "
                         f"Valid: {list(mapping.keys())}")
    return factory()


# ---------------------------------------------------------------------------
# ActiveLivenessSession — one per user session
# ---------------------------------------------------------------------------

class ActiveLivenessSession:
    """
    Processes video frames and tracks completion of an ordered list of challenges.
    Created by ActiveLivenessEngine.new_session().
    """

    def __init__(self, challenges: List[str]):
        if not challenges:
            raise ValueError("Challenge list cannot be empty.")

        self._challenges  = challenges
        self._trackers    = [_build_tracker(c) for c in challenges]
        self._current_idx = 0
        self._all_done    = False
        self._timed_out   = False
        self._start_time  = time.time()
        self._frame_count = 0          # for periodic metric logging
        self._log_every   = 15         # log metrics every N frames (~0.5s at 30fps)

        logger.info(f"ActiveLivenessSession started with challenges: {challenges}")

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        landmarks  # mediapipe NormalizedLandmarkList or None
    ) -> FrameResult:
        """
        Feed one video frame (landmarks pre-extracted by the orchestrator).

        Args:
            frame_bgr:  BGR frame (used only for shape info here).
            landmarks:  mediapipe face mesh landmark result, or None if no face.

        Returns:
            FrameResult with current state.
        """
        h, w = frame_bgr.shape[:2]
        frame_shape = (h, w)
        self._frame_count += 1

        # Check timeout — enforce it, don't just log
        elapsed = time.time() - self._start_time
        if elapsed > config.CHALLENGE_TIMEOUT_SECONDS and not self._all_done and not self._timed_out:
            self._timed_out = True
            logger.warning(f"Challenge session timed out after {elapsed:.1f}s.")

        if self._timed_out or self._all_done or landmarks is None:
            if landmarks is None and self._frame_count % self._log_every == 0:
                logger.debug("No face landmarks detected this frame.")
            return self._build_result(
                challenge_completed=False,
                landmarks_detected=(landmarks is not None),
                landmarks=landmarks,
                frame_shape=frame_shape
            )

        # ── Periodic metric logging — shows live values in terminal ──────
        # Use this to tune thresholds: watch what EAR/MAR/head values
        # your face produces naturally, then set thresholds just below those.
        if self._frame_count % self._log_every == 0:
            try:
                ear    = _compute_ear(landmarks, frame_shape)
                mar    = _compute_mar(landmarks, frame_shape)
                smile  = _compute_smile_ratio(landmarks, frame_shape)
                head   = _compute_head_offset(landmarks, frame_shape)
                current_challenge = (
                    self._challenges[self._current_idx]
                    if self._current_idx < len(self._challenges) else "done"
                )
                logger.info(
                    f"[metrics] challenge={current_challenge!r}  "
                    f"EAR={ear:.3f}(thr<{config.EAR_CLOSED_THRESHOLD})  "
                    f"MAR={mar:.3f}(thr>{config.MAR_OPEN_THRESHOLD})  "
                    f"smile={smile:.3f}(thr>{config.SMILE_RATIO_THRESHOLD})  "
                    f"head={head:+.3f}(thr±{config.HEAD_TURN_THRESHOLD})"
                )
            except Exception:
                pass

        # Feed landmarks to current tracker
        tracker = self._trackers[self._current_idx]
        just_completed = tracker.update(landmarks, frame_shape)

        if just_completed:
            logger.info(f"Challenge '{self._challenges[self._current_idx]}' completed.")
            self._current_idx += 1
            if self._current_idx >= len(self._challenges):
                self._all_done = True

        return self._build_result(
            challenge_completed=just_completed,
            landmarks_detected=True,
            landmarks=landmarks,
            frame_shape=frame_shape
        )

    @property
    def all_done(self) -> bool:
        return self._all_done

    @property
    def timed_out(self) -> bool:
        return self._timed_out

    @property
    def completed_challenges(self) -> List[str]:
        return self._challenges[:self._current_idx]

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _build_result(
        self,
        challenge_completed: bool,
        landmarks_detected: bool,
        landmarks,
        frame_shape: Tuple[int, int]
    ) -> FrameResult:

        current = (
            self._challenges[self._current_idx]
            if self._current_idx < len(self._challenges)
            else None
        )

        ear = mar = smile_ratio = head_offset = None
        if landmarks_detected and landmarks is not None:
            try:
                ear         = _compute_ear(landmarks, frame_shape)
                mar         = _compute_mar(landmarks, frame_shape)
                smile_ratio = _compute_smile_ratio(landmarks, frame_shape)
                head_offset = _compute_head_offset(landmarks, frame_shape)
            except Exception:
                pass   # Landmark compute errors are non-fatal

        return FrameResult(
            current_challenge   = current,
            challenge_index     = self._current_idx,
            total_challenges    = len(self._challenges),
            challenge_completed = challenge_completed,
            all_done            = self._all_done,
            timed_out           = self._timed_out,
            landmarks_detected  = landmarks_detected,
            ear                 = ear,
            mar                 = mar,
            smile_ratio         = smile_ratio,
            head_offset         = head_offset,
        )


# ---------------------------------------------------------------------------
# ActiveLivenessEngine — singleton, owns the MediaPipe model
# ---------------------------------------------------------------------------

class ActiveLivenessEngine:
    """
    Loads MediaPipe Face Mesh once and creates sessions on demand.

    Usage:
        engine = ActiveLivenessEngine()
        session = engine.new_session(["blink", "turn_right"])
        while True:
            frame = grab_frame()
            landmarks = engine.get_landmarks(frame)
            result = session.process_frame(frame, landmarks)
    """

    _MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    )

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence:  float = 0.5,
    ):
        model_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task"
        )
        if not os.path.exists(model_path):
            logger.info("Downloading FaceLandmarker model (one-time ~30 MB)…")
            urllib.request.urlretrieve(self._MODEL_URL, model_path)

        options = _mp_vision.FaceLandmarkerOptions(
            base_options=_mp_python.BaseOptions(model_asset_path=model_path),
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = _mp_vision.FaceLandmarker.create_from_options(options)
        logger.info("ActiveLivenessEngine ready (MediaPipe FaceLandmarker loaded).")

    def get_landmarks(self, frame_bgr: np.ndarray):
        """
        Run MediaPipe on a BGR frame.
        Returns a list of NormalizedLandmark (each has .x, .y, .z), or None.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if result.face_landmarks:
            return result.face_landmarks[0]
        return None

    def new_session(self, challenges: List[str]) -> ActiveLivenessSession:
        """Create a fresh challenge session."""
        return ActiveLivenessSession(challenges)

    def close(self):
        self._landmarker.close()


# ---------------------------------------------------------------------------
# Landmark metric functions
# ---------------------------------------------------------------------------

def _lm(landmarks, idx: int, shape: Tuple[int, int]) -> np.ndarray:
    """Convert a normalised landmark to pixel coordinates."""
    h, w = shape
    lm = landmarks[idx]
    return np.array([lm.x * w, lm.y * h])


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _compute_ear(landmarks, shape: Tuple[int, int]) -> float:
    """
    Eye Aspect Ratio averaged over both eyes.
    EAR = (|P2-P6| + |P3-P5|) / (2 * |P1-P4|)
    """
    def ear_one(indices):
        p = [_lm(landmarks, i, shape) for i in indices]
        vertical = _dist(p[1], p[5]) + _dist(p[2], p[4])
        horizontal = _dist(p[0], p[3])
        return vertical / (2.0 * horizontal + 1e-6)

    left_ear  = ear_one(config.LEFT_EYE_LANDMARKS)
    right_ear = ear_one(config.RIGHT_EYE_LANDMARKS)
    return round((left_ear + right_ear) / 2.0, 4)


def _compute_mar(landmarks, shape: Tuple[int, int]) -> float:
    """
    Mouth Aspect Ratio (MAR).
    MAR = vertical_mouth_opening / horizontal_mouth_width
    """
    upper = _lm(landmarks, config.MOUTH_UPPER_LIP,    shape)
    lower = _lm(landmarks, config.MOUTH_LOWER_LIP,    shape)
    left  = _lm(landmarks, config.MOUTH_LEFT_CORNER,  shape)
    right = _lm(landmarks, config.MOUTH_RIGHT_CORNER, shape)

    vertical   = _dist(upper, lower)
    horizontal = _dist(left, right)
    return round(vertical / (horizontal + 1e-6), 4)


def _compute_smile_ratio(landmarks, shape: Tuple[int, int]) -> float:
    """
    Smile ratio = mouth width / face width.
    A smile widens the mouth relative to the face.
    """
    left_mouth  = _lm(landmarks, config.MOUTH_LEFT_CORNER,  shape)
    right_mouth = _lm(landmarks, config.MOUTH_RIGHT_CORNER, shape)
    left_face   = _lm(landmarks, config.FACE_LEFT_EDGE,     shape)
    right_face  = _lm(landmarks, config.FACE_RIGHT_EDGE,    shape)

    mouth_width = _dist(left_mouth, right_mouth)
    face_width  = _dist(left_face,  right_face) + 1e-6
    return round(mouth_width / face_width, 4)


def _compute_head_offset(landmarks, shape: Tuple[int, int]) -> float:
    """
    Head turn offset ratio.
    = (nose_x - eye_midpoint_x) / eye_span_width

    Neutral: ~0.0
    Turned left:  < -HEAD_TURN_THRESHOLD
    Turned right: >  HEAD_TURN_THRESHOLD
    """
    nose       = _lm(landmarks, config.NOSE_TIP,         shape)
    left_eye   = _lm(landmarks, config.LEFT_EYE_OUTER,   shape)
    right_eye  = _lm(landmarks, config.RIGHT_EYE_OUTER,  shape)

    eye_mid_x  = (left_eye[0] + right_eye[0]) / 2.0
    eye_span   = abs(left_eye[0] - right_eye[0]) + 1e-6
    return round((nose[0] - eye_mid_x) / eye_span, 4)