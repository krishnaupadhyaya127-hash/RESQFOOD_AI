from PIL import Image
from transformers import pipeline


# ============================================================
# FOOD AI
# ============================================================

_food_classifier = None


def get_food_classifier():
    """
    Load the image classification model only when required.
    This prevents the model from loading repeatedly.
    """

    global _food_classifier

    if _food_classifier is None:

        _food_classifier = pipeline(
            "image-classification",
            model="nateraw/food"
        )

    return _food_classifier


def verify_food_image(image):
    """
    Check whether the uploaded camera image
    appears to contain food.

    Returns:
        {
            "is_food": True/False,
            "confidence": float,
            "label": str
        }
    """

    try:

        # ----------------------------------------------------
        # Convert Streamlit image to PIL image
        # ----------------------------------------------------

        if hasattr(image, "getvalue"):

            image_bytes = image.getvalue()

            from io import BytesIO

            pil_image = Image.open(
                BytesIO(image_bytes)
            ).convert("RGB")

        elif isinstance(image, Image.Image):

            pil_image = image.convert("RGB")

        else:

            return {
                "is_food": False,
                "confidence": 0.0,
                "label": "Invalid image"
            }

        # ----------------------------------------------------
        # AI MODEL
        # ----------------------------------------------------

        classifier = get_food_classifier()

        results = classifier(
            pil_image,
            top_k=5
        )

        if not results:

            return {
                "is_food": False,
                "confidence": 0.0,
                "label": "Unknown"
            }

        # ----------------------------------------------------
        # BEST PREDICTION
        # ----------------------------------------------------

        best = results[0]

        label = str(
            best.get("label", "Unknown")
        )

        confidence = float(
            best.get("score", 0.0)
        )

        # ----------------------------------------------------
        # FOOD CONFIDENCE THRESHOLD
        # ----------------------------------------------------

        FOOD_THRESHOLD = 0.35

        is_food = (
            confidence >= FOOD_THRESHOLD
        )

        return {
            "is_food": is_food,
            "confidence": confidence,
            "label": label
        }

    except Exception as e:

        print(
            "Food AI error:",
            e
        )

        return {
            "is_food": False,
            "confidence": 0.0,
            "label": "AI verification failed"
        }


def get_food_result_message(result):
    """
    Generate a simple user-facing message.
    """

    confidence = (
        result["confidence"] * 100
    )

    label = result["label"]

    if result["is_food"]:

        return (
            f"🤖 AI Food Verification: "
            f"Food detected ({confidence:.1f}% confidence)"
        )

    return (
        f"🤖 AI Food Verification failed. "
        f"The image does not appear to contain food "
        f"({confidence:.1f}% confidence)."
    )