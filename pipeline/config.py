"""
config.py — All tunable thresholds and constants for the KYC pipeline.
Adjust these based on real-world testing with your user population.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Root of the passive liveness engine — lives inside YellowSense_liveness/
ANTISPOOF_ENGINE_PATH = os.path.join(
    os.path.dirname(__file__), '..', 'antispoof_engine'
)

# Model directory inside the engine
ANTISPOOF_MODEL_DIR = os.path.join(
    ANTISPOOF_ENGINE_PATH, 'resources', 'anti_spoof_models'
)

# ---------------------------------------------------------------------------
# Passive Liveness
# ---------------------------------------------------------------------------

# Minimum average real-face score across sampled frames to pass (0.0–1.0)
PASSIVE_SCORE_THRESHOLD = 0.80

# How many frames to sample for the passive check
# More frames = more reliable, but slower
PASSIVE_FRAME_SAMPLE_COUNT = 10

# ---------------------------------------------------------------------------
# Active Liveness — Challenges
# ---------------------------------------------------------------------------

# Pool of available challenges — randomly sampled each session
CHALLENGE_POOL = ["blink"]

# How many challenges to present per session
NUM_CHALLENGES = 1

# Max seconds the user has to complete ALL challenges before session fails
CHALLENGE_TIMEOUT_SECONDS = 30

# Minimum consecutive frames to confirm a completed challenge
# (prevents single-frame noise from triggering completion)
CHALLENGE_CONFIRM_FRAMES = 3

# ---- Blink (Eye Aspect Ratio) ----
# EAR formula: (|P2-P6| + |P3-P5|) / (2 * |P1-P4|)
# Eyes open → EAR ~0.25–0.35  |  Eyes closed → EAR ~0.10–0.18
EAR_CLOSED_THRESHOLD    = 0.22   # below this = eye considered closed
EAR_OPEN_THRESHOLD      = 0.27   # back above this = blink complete
BLINK_MIN_CLOSED_FRAMES = 2      # frames eye must stay closed to count

# ---- Smile ----
# Ratio = (mouth_width) / (face_width)
# Neutral face ~0.35–0.40  |  Smile ~0.45+
SMILE_RATIO_THRESHOLD = 0.44
SMILE_CONFIRM_FRAMES  = 4

# ---- Head Turn (Left / Right) ----
# Nose offset ratio = (nose_x - eye_midpoint_x) / eye_span_width
# Neutral: ~0.0  |  Left turn: < -0.10  |  Right turn: > +0.10
HEAD_TURN_THRESHOLD = 0.10

# ---- Open Mouth ----
# MAR = (upper_lip to lower_lip) / (left_corner to right_corner)
# Closed ~0.0–0.1  |  Open ~0.45+
MAR_OPEN_THRESHOLD   = 0.40
MAR_CONFIRM_FRAMES   = 3

# ---------------------------------------------------------------------------
# Face Match
# ---------------------------------------------------------------------------

INSIGHTFACE_MODEL = 'buffalo_l'

# Cosine similarity threshold for same-person decision (embeddings are L2-normalised)
# Genuine pairs typically > 0.40  |  Impostor pairs typically < 0.20
FACE_MATCH_THRESHOLD = 0.40

# Frame quality metric: minimum Laplacian variance (sharpness) for best-frame selection
MIN_SHARPNESS_SCORE = 50.0

# ---------------------------------------------------------------------------
# Face Landmark Index Reference
# ---------------------------------------------------------------------------

# Left eye (from camera's view — person's RIGHT eye)
LEFT_EYE_LANDMARKS  = [362, 385, 387, 263, 373, 380]

# Right eye (from camera's view — person's LEFT eye)
RIGHT_EYE_LANDMARKS = [33, 160, 158, 133, 153, 144]

# Nose tip (used for head turn estimation)
NOSE_TIP = 4

# Eye outer corners (used as horizontal reference for head turn)
LEFT_EYE_OUTER  = 263
RIGHT_EYE_OUTER = 33

# Mouth landmarks
MOUTH_LEFT_CORNER  = 61
MOUTH_RIGHT_CORNER = 291
MOUTH_UPPER_LIP    = 13
MOUTH_LOWER_LIP    = 14

# Face bounding landmarks (for face width estimation)
FACE_LEFT_EDGE  = 234
FACE_RIGHT_EDGE = 454
