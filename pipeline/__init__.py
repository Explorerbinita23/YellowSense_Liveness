"""
KYC Pipeline — Liveness + Face Match
-------------------------------------
Modules:
  config           — all thresholds & constants
  passive_liveness — passive liveness detection engine
  active_liveness  — challenge-response engine
  face_match       — face embedding & match engine
  orchestrator     — session state machine & coordinator
"""