"""Multi-label encoders, TF-IDF baseline, post-hoc calibration, and cached LLM clients."""

from nuzul.models.calibration import TemperatureScaler, compute_ece
from nuzul.models.tfidf_baseline import CalibratedTfidfRouter, build_synthetic_demo_router

__all__ = [
    "CalibratedTfidfRouter",
    "TemperatureScaler",
    "build_synthetic_demo_router",
    "compute_ece",
]
