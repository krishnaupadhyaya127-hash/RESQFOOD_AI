# ============================================================
# ResQFood AI — Food AI Module Wrapper
# ============================================================
# Forwards to the production-grade food_quality_ai engine
# (OpenCV Haar + MobileNetV3 + 3D Texture Roughness Pipeline)

from typing import Any, Dict
from food_quality_ai import (
    assess_food_quality,
    verify_food_image,
    get_food_result_message
)

__all__ = [
    "assess_food_quality",
    "verify_food_image",
    "get_food_result_message"
]