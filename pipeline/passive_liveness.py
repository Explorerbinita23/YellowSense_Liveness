"""
passive_liveness.py
--------------------
Passive liveness detection engine.

Given a BGR frame + face bounding box, runs two pretrained CNN models
at different scales and averages their softmax outputs.
Returns a score (0.0–1.0) representing confidence that the face is REAL.

Works by analysing texture and colour artefacts in YCrCb and HSV colour
space that are present in printed photos and replay video attacks but
invisible to the human eye.
"""

import os
import sys
import logging
import numpy as np
import cv2
from typing import Tuple, Optional, List

from . import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Load passive liveness engine
# ---------------------------------------------------------------------------

def _setup_engine_import() -> bool:
    """
    Inserts the passive liveness engine into sys.path.
    Returns True if import succeeds, False otherwise.
    """
    engine_path = os.path.abspath(config.ANTISPOOF_ENGINE_PATH)
    if not os.path.isdir(engine_path):
        logger.error(
            f"Passive liveness engine not found at: {engine_path}"
        )
        return False

    if engine_path not in sys.path:
        sys.path.insert(0, engine_path)

    try:
        global AntiSpoofPredict, CropImage, parse_model_name
        from src.anti_spoof_predict import AntiSpoofPredict   # noqa
        from src.generate_patches import CropImage             # noqa
        from src.utility import parse_model_name              # noqa
        return True
    except ImportError as e:
        logger.error(f"Could not load passive liveness engine: {e}")
        return False


PASSIVE_ENGINE_AVAILABLE = _setup_engine_import()


# ---------------------------------------------------------------------------
# PassiveLivenessChecker
# ---------------------------------------------------------------------------

class PassiveLivenessChecker:
    """
    Runs passive liveness inference on a single frame.

    Usage:
        checker = PassiveLivenessChecker()
        score = checker.check(frame_bgr, bbox)
        # score > 0.80 → likely real face
    """

    def __init__(self, device_id: int = 0):
        if not PASSIVE_ENGINE_AVAILABLE:
            raise RuntimeError(
                "Passive liveness engine not available. "
                "Check that antispoof_engine/ is present in the project root."
            )

        model_dir = os.path.abspath(config.ANTISPOOF_MODEL_DIR)
        if not os.path.isdir(model_dir):
            raise RuntimeError(
                f"Passive liveness model directory not found: {model_dir}"
            )

        self._model_dir   = model_dir
        self._predictor   = AntiSpoofPredict(device_id)
        self._cropper     = CropImage()
        self._model_names = [
            f for f in os.listdir(model_dir) if f.endswith('.pth')
        ]

        if not self._model_names:
            raise RuntimeError(f"No model files found in {model_dir}")

        logger.info(
            f"PassiveLivenessChecker loaded {len(self._model_names)} model(s)."
        )

    def check(
        self,
        frame_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int]
    ) -> Tuple[float, str]:
        """
        Run passive liveness check on one frame.

        Args:
            frame_bgr: Full BGR frame from camera (H x W x 3).
            bbox:      Face bounding box as (x1, y1, x2, y2) in pixels.

        Returns:
            (score, label)
            score  — float in [0, 1]. Higher = more confident it's a REAL face.
            label  — "real" | "spoof"
        """
        prediction = np.zeros((1, 3))

        for model_name in self._model_names:
            h_input, w_input, model_type, scale = parse_model_name(model_name)

            crop_params = {
                "org_img": frame_bgr,
                "bbox":    bbox,
                "scale":   scale,
                "out_w":   w_input,
                "out_h":   h_input,
                "crop":    True,
            }
            if scale is None:
                crop_params["crop"] = False

            cropped = self._cropper.crop(**crop_params)
            prediction += self._predictor.predict(
                cropped, os.path.join(self._model_dir, model_name)
            )

        score_real = float(prediction[0][1]) / len(self._model_names)
        label      = "real" if score_real >= config.PASSIVE_SCORE_THRESHOLD else "spoof"

        return round(float(score_real), 4), label


# ---------------------------------------------------------------------------
# PassiveLivenessSession — running accumulator used by the orchestrator
# ---------------------------------------------------------------------------

class PassiveLivenessSession:
    """
    Collects passive scores over multiple frames and gives a final verdict.
    """

    def __init__(self, checker: PassiveLivenessChecker):
        self._checker = checker
        self._scores: List[float] = []

    def add_frame(
        self,
        frame_bgr: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]]
    ) -> Optional[float]:
        if bbox is None:
            return None

        score, _ = self._checker.check(frame_bgr, bbox)
        self._scores.append(score)
        return score

    @property
    def sample_count(self) -> int:
        return len(self._scores)

    @property
    def average_score(self) -> float:
        if not self._scores:
            return 0.0
        return float(np.mean(self._scores))

    def verdict(self) -> Tuple[bool, float]:
        """
        Returns (passed, average_score).
        passed = True if average score exceeds threshold AND
                 we have enough samples.
        """
        if self.sample_count < config.PASSIVE_FRAME_SAMPLE_COUNT:
            return False, self.average_score

        passed = self.average_score >= config.PASSIVE_SCORE_THRESHOLD
        return passed, self.average_score
