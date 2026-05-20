"""
face_match.py
--------------
Face matching module using InsightFace ArcFace (buffalo_l).

What ArcFace does:
  Projects a face image into a 512-dimensional embedding space where
  the same person's embeddings cluster together (cosine similarity > threshold)
  and different people's embeddings are far apart.

  Embeddings are L2-normalised → cosine similarity = dot product.

Key design decisions:
  - FaceMatcher accepts a shared FaceAnalysis instance — NO double model load.
    KYCPipeline creates one FaceAnalysis and passes it everywhere that needs it.
  - Session state (best frame) lives in KYCSession, NOT here.
    This makes FaceMatcher stateless and safe for concurrent users.
  - Threshold 0.40: conservative for KYC/banking. Tune down to 0.35 if you
    see too many false rejections (poor ID photo quality, ageing, etc.)

Usage:
    # Pipeline creates face_app once
    face_app = FaceAnalysis(...)
    face_app.prepare(...)

    matcher = FaceMatcher(face_app)

    # KYCSession tracks best frame, passes it at match time
    result = matcher.match(live_frame_bgr, id_photo_bgr)
    print(result.passed, result.similarity)
"""

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from . import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class FaceMatchResult:
    passed: bool                     # True = same person
    similarity: float                # cosine similarity [-1, 1], higher = more similar
    threshold: float                 # threshold used for decision
    live_face_detected: bool         # was a face found in the live frame?
    id_face_detected: bool           # was a face found in the ID photo?
    error: Optional[str] = None      # error message if something went wrong

    @property
    def similarity_pct(self) -> float:
        """Similarity as 0–100% for display purposes."""
        return round(max(0.0, self.similarity) * 100, 1)


# ---------------------------------------------------------------------------
# FaceMatcher — stateless, safe for concurrent sessions
# ---------------------------------------------------------------------------

class FaceMatcher:
    """
    Stateless face embedding comparator.
    Accepts a shared FaceAnalysis instance — does NOT load models itself.
    No session state lives here — best-frame tracking is in KYCSession.
    """

    def __init__(self, face_app: FaceAnalysis):
        """
        Args:
            face_app: Shared, already-prepared InsightFace FaceAnalysis instance.
                      Created once in KYCPipeline and reused across all sessions.
        """
        self._app = face_app
        logger.info("FaceMatcher ready (using shared FaceAnalysis).")

    # ------------------------------------------------------------------ #
    # Face matching — fully stateless
    # ------------------------------------------------------------------ #

    def match(
        self,
        live_frame_bgr: np.ndarray,
        id_photo_bgr: np.ndarray,
        threshold: float = config.FACE_MATCH_THRESHOLD,
    ) -> FaceMatchResult:
        """
        Compare the live face frame against the ID photo face.

        Args:
            live_frame_bgr: Best captured frame from the liveness session (BGR).
                            Selected by KYCSession based on sharpness + detection conf.
            id_photo_bgr:   BGR image of the government ID (full card or cropped face).
            threshold:      Cosine similarity cutoff. Default from config.

        Returns:
            FaceMatchResult
        """
        live_emb, _ = self._get_embedding(live_frame_bgr, "live frame")
        id_emb,   _ = self._get_embedding(id_photo_bgr,   "ID photo")

        if live_emb is None:
            return FaceMatchResult(
                passed=False, similarity=0.0, threshold=threshold,
                live_face_detected=False, id_face_detected=(id_emb is not None),
                error="No face detected in live frame."
            )

        if id_emb is None:
            return FaceMatchResult(
                passed=False, similarity=0.0, threshold=threshold,
                live_face_detected=True, id_face_detected=False,
                error="No face detected in ID photo. Check image quality."
            )

        similarity = float(np.dot(live_emb, id_emb))   # both L2-normalised → dot = cosine sim
        passed     = similarity >= threshold

        logger.info(
            f"Face match: similarity={similarity:.4f} threshold={threshold} "
            f"→ {'PASS' if passed else 'FAIL'}"
        )

        return FaceMatchResult(
            passed             = passed,
            similarity         = round(similarity, 4),
            threshold          = threshold,
            live_face_detected = True,
            id_face_detected   = True,
        )

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _get_embedding(
        self,
        image_bgr: np.ndarray,
        label: str = ""
    ) -> Tuple[Optional[np.ndarray], float]:
        """
        Detect the largest face and return its L2-normalised 512-dim embedding.
        Returns (None, 0.0) if no face detected.
        """
        faces = self._app.get(image_bgr)

        if not faces:
            logger.warning(f"No face detected in {label}.")
            return None, 0.0

        face      = max(faces, key=lambda f: f.det_score)
        embedding = face.embedding
        embedding = embedding / (np.linalg.norm(embedding) + 1e-6)  # L2-normalise
        return embedding, float(face.det_score)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _laplacian_sharpness(image_bgr: np.ndarray) -> float:
    """
    Measure image sharpness using variance of Laplacian.
    Higher = sharper. Blurry images → low variance.
    Threshold: > 50 is considered acceptable for face match.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def preprocess_id_photo(id_image_bgr: np.ndarray) -> np.ndarray:
    """
    Basic preprocessing for ID card photos before face matching.
    - Resize to a consistent width (keeps aspect ratio)
    - Slight contrast normalisation (CLAHE on luminance channel)
    Call this before passing the ID photo to FaceMatcher.match().
    """
    # Resize to 800px wide max (preserves aspect)
    h, w = id_image_bgr.shape[:2]
    if w > 800:
        scale = 800 / w
        id_image_bgr = cv2.resize(
            id_image_bgr,
            (800, int(h * scale)),
            interpolation=cv2.INTER_LANCZOS4
        )

    # CLAHE contrast normalisation on L channel
    lab   = cv2.cvtColor(id_image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l     = clahe.apply(l)
    lab   = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)