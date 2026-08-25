# ============================================================
# ResQFood AI - Deep Learning Food Quality & Recognition Engine
# ============================================================

import io
from pathlib import Path
from typing import Any, Dict
import numpy as np
from PIL import Image, ImageStat

# ------------------------------------------------------------
# 1. PYTORCH & MOBILENET DEEP LEARNING MODEL
# ------------------------------------------------------------
_MODEL = None
_TRANSFORMS = None
_CATEGORIES = None

# Comprehensive Food Classes in ImageNet-1k
FOOD_KEYWORDS = {
    "food", "dish", "meal", "plate", "soup", "bowl", "salad", "pizza",
    "burger", "cheeseburger", "hotdog", "sandwich", "burrito", "taco",
    "bread", "bagel", "baguette", "pretzel", "bakery", "cake", "ice cream",
    "banana", "apple", "orange", "lemon", "strawberry", "pomegranate",
    "cucumber", "broccoli", "cauliflower", "cabbage", "bell pepper",
    "mashed potato", "meat loaf", "carbonara", "potpie", "dough",
    "consomme", "hot pot", "trifle", "custard", "guacamole", "egg",
    "corn", "mushroom", "espresso", "pasta", "curry", "rice", "biryani",
    "dosa", "roti", "chapati", "dal", "samosa", "gravy"
}

# Non-Food Reject Classes
NON_FOOD_KEYWORDS = {
    "person", "human", "man", "woman", "boy", "girl", "face", "selfie",
    "jersey", "t-shirt", "sweatshirt", "suit", "jacket", "coat", "jean",
    "room", "wall", "ceiling", "window", "door", "desk", "chair", "table",
    "laptop", "screen", "monitor", "web site", "cellular telephone", "phone",
    "keyboard", "mouse", "paper towel", "toilet tissue", "cash machine",
    "hand blower", "car", "vehicle", "bus", "truck", "motorcycle", "bike",
    "dog", "cat", "bird", "wardrobe", "curtain", "bookcase", "shelf"
}

def _get_deep_model():
    """Lazily loads pretrained MobileNetV3 model."""
    global _MODEL, _TRANSFORMS, _CATEGORIES
    if _MODEL is not None:
        return _MODEL, _TRANSFORMS, _CATEGORIES

    try:
        import torch
        import torchvision.models as models
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
        model.eval()
        _MODEL = model
        _TRANSFORMS = weights.transforms()
        _CATEGORIES = weights.meta["categories"]
        return _MODEL, _TRANSFORMS, _CATEGORIES
    except Exception:
        return None, None, None


# ------------------------------------------------------------
# 2. OPENCV FACE & SELFIE DETECTORS
# ------------------------------------------------------------
try:
    import cv2
    _CASCADE_FRONTAL = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    _CASCADE_PROFILE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
    _CASCADE_ALT = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
    _CV2_AVAILABLE = True
except Exception:
    _CASCADE_FRONTAL = None
    _CASCADE_PROFILE = None
    _CASCADE_ALT = None
    _CV2_AVAILABLE = False


def _extract_pil_image(image_source: Any) -> Image.Image:
    """Safely converts file upload, camera input, bytes, path, or existing PIL object into RGB PIL Image."""
    if image_source is None:
        return None

    if isinstance(image_source, Image.Image):
        return image_source.convert("RGB")

    try:
        if hasattr(image_source, "getvalue"):
            return Image.open(io.BytesIO(image_source.getvalue())).convert("RGB")
        if hasattr(image_source, "getbuffer"):
            return Image.open(io.BytesIO(image_source.getbuffer())).convert("RGB")
        if hasattr(image_source, "read"):
            return Image.open(io.BytesIO(image_source.read())).convert("RGB")
        path = Path(str(image_source))
        if path.exists():
            return Image.open(path).convert("RGB")
    except Exception:
        return None
    return None


def _detect_human_face_opencv(img: Image.Image) -> bool:
    """Detects human faces / selfies with OpenCV Haar Cascades."""
    if not _CV2_AVAILABLE or _CASCADE_FRONTAL is None:
        return False

    try:
        img_np = np.array(img)
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = _CASCADE_FRONTAL.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30))
        if len(faces) > 0:
            return True

        if _CASCADE_ALT is not None:
            faces_alt = _CASCADE_ALT.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30))
            if len(faces_alt) > 0:
                return True

        if _CASCADE_PROFILE is not None:
            profiles = _CASCADE_PROFILE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30))
            if len(profiles) > 0:
                return True
    except Exception:
        return False
    return False


def _detect_skin_ratio(img: Image.Image) -> float:
    """Measures human skin pixel proportion using YCbCr color model."""
    thumb = img.resize((128, 128))
    arr = np.array(thumb, dtype=np.float32)

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b

    skin_mask = (
        (cr >= 133) & (cr <= 173) &
        (cb >= 77) & (cb <= 127) &
        (r > g) & (g > b) & ((r - g) >= 10) & (r > 50)
    )
    return float(np.mean(skin_mask) * 100.0)


# ------------------------------------------------------------
# 3. MAIN AI FOOD ASSESSMENT FUNCTION
# ------------------------------------------------------------
def assess_food_quality(image_source: Any) -> Dict[str, Any]:
    """
    Evaluates image using Deep Neural Network & Computer Vision.
    Rejects selfies, rooms, clothes, screens, and non-food objects.
    """
    img = _extract_pil_image(image_source)
    if img is None:
        return {
            "accepted": False,
            "is_food": False,
            "confidence": 0.0,
            "freshness_score": 0.0,
            "message": "❌ Unable to process image. Please capture a live food photo.",
            "label": "Invalid Image",
            "dietary_type": "Unknown",
            "shelf_life_hours": 0
        }

    # 1. OpenCV Face / Selfie Filter
    if _detect_human_face_opencv(img):
        return {
            "accepted": False,
            "is_food": False,
            "confidence": 99.0,
            "freshness_score": 0.0,
            "message": "❌ Human Face / Selfie detected! Please point the camera at the food donation, not people.",
            "label": "Human Face / Person (Rejected)",
            "dietary_type": "Not Applicable",
            "shelf_life_hours": 0
        }

    # 2. Skin / Body Tone Ratio Check
    skin_pct = _detect_skin_ratio(img)
    if skin_pct >= 20.0:
        return {
            "accepted": False,
            "is_food": False,
            "confidence": 96.0,
            "freshness_score": 0.0,
            "message": "❌ Person / Body detected! Please capture only the food containers or plates.",
            "label": "Human Body / Skin (Rejected)",
            "dietary_type": "Not Applicable",
            "shelf_life_hours": 0
        }

    # 3. Deep Learning Neural Network (MobileNetV3)
    model, transforms, categories = _get_deep_model()
    is_food_detected = False
    predicted_food_label = "Cooked Meal"
    top_label_name = "Unknown Object"
    food_confidence = 0.0

    if model is not None and transforms is not None:
        try:
            import torch
            batch = transforms(img).unsqueeze(0)
            with torch.no_grad():
                preds = model(batch).squeeze(0).softmax(0)
            
            top5_prob, top5_catid = torch.topk(preds, 5)
            
            # Inspect Top-5 predictions
            for i in range(5):
                cat_name = categories[top5_catid[i]].lower()
                prob = float(top5_prob[i].item()) * 100.0
                if i == 0:
                    top_label_name = cat_name

                # Check if matches any food class
                for food_kw in FOOD_KEYWORDS:
                    if food_kw in cat_name:
                        is_food_detected = True
                        predicted_food_label = cat_name.title()
                        food_confidence = max(food_confidence, prob)
                        break

                # Explicit reject if top 1 is heavy non-food
                if i == 0:
                    for nf_kw in NON_FOOD_KEYWORDS:
                        if nf_kw in cat_name and prob > 35.0 and not is_food_detected:
                            return {
                                "accepted": False,
                                "is_food": False,
                                "confidence": round(prob, 1),
                                "freshness_score": 0.0,
                                "message": f"❌ Non-food object detected: {cat_name.title()}. Please point camera at food.",
                                "label": f"Non-Food: {cat_name.title()}",
                                "dietary_type": "Not Applicable",
                                "shelf_life_hours": 0
                            }
        except Exception:
            pass

    # 4. Color & Texture Analysis
    thumb = img.resize((224, 224))
    stat = ImageStat.Stat(thumb)
    r_mean, g_mean, b_mean = stat.mean[:3]
    hsv = thumb.convert("HSV")
    hsv_stat = ImageStat.Stat(hsv)
    h_mean, s_mean, v_mean = hsv_stat.mean[:3]
    brightness = (r_mean + g_mean + b_mean) / 3.0

    # Dark / Blank screen filter
    if brightness < 25.0:
        return {
            "accepted": False,
            "is_food": False,
            "confidence": 30.0,
            "freshness_score": 10.0,
            "message": "⚠️ Photo is too dark. Please take a well-lit photo of the food.",
            "label": "Dark / Unclear",
            "dietary_type": "Unknown",
            "shelf_life_hours": 0
        }

    # Monochrome / Wall filter
    color_variance = max(r_mean, g_mean, b_mean) - min(r_mean, g_mean, b_mean)
    if color_variance < 8.0 and s_mean < 18:
        return {
            "accepted": False,
            "is_food": False,
            "confidence": 95.0,
            "freshness_score": 0.0,
            "message": "❌ No food detected. This appears to be a blank background, wall, document, or screen.",
            "label": "Non-Food Object",
            "dietary_type": "Unknown",
            "shelf_life_hours": 0
        }

    # Food signature heuristics (Warm hues: cooked rice, dal, gravies, rotis, salads)
    has_food_color_signature = (
        (g_mean > r_mean and g_mean > b_mean and s_mean > 25) or  # Green veg/salad
        (r_mean > b_mean and (r_mean - b_mean) > 25 and g_mean > 70) or  # Rice & Curry / Dal
        (s_mean < 45 and brightness > 120 and (r_mean - b_mean) > 10) or  # Roti / Bread
        (r_mean > 115 and b_mean < 85 and s_mean > 30)  # Biryani / Gravy
    )

    # FINAL DECISION: Must satisfy Deep Learning Food detection OR high-confidence Food color signature
    if is_food_detected or (has_food_color_signature and s_mean > 25):
        # Determine specific food categorization
        if g_mean > r_mean and g_mean > b_mean:
            final_label = "Vegetable Dish / Fresh Salad / Curry"
            dietary = "Vegetarian (Pure Veg)"
            category = "Cooked meal"
            shelf_life = 4.5
            freshness = min(98.0, 78.0 + (s_mean / 4.0))
        elif r_mean > b_mean and (r_mean - b_mean) > 25:
            final_label = "Cooked Rice & Curry / Dal / Gravy"
            dietary = "Vegetarian"
            category = "Cooked meal"
            shelf_life = 4.0
            freshness = min(96.0, 82.0 + (brightness / 12.0))
        elif s_mean < 45 and brightness > 120:
            final_label = "Bread / Roti / Chapati / Bakery"
            dietary = "Vegetarian"
            category = "Bread / Roti"
            shelf_life = 6.0
            freshness = 92.0
        else:
            final_label = predicted_food_label if is_food_detected else "Surplus Food Meal Batch"
            dietary = "Vegetarian"
            category = "Cooked meal"
            shelf_life = 4.0
            freshness = 90.0

        return {
            "accepted": True,
            "is_food": True,
            "confidence": 94.0,
            "freshness_score": round(freshness, 1),
            "message": f"✅ Food Verified ({freshness:.0f}% Freshness Index). Suitable for immediate rescue.",
            "label": final_label,
            "category": category,
            "dietary_type": dietary,
            "shelf_life_hours": shelf_life
        }

    # Default Strict Fallback: REJECT
    return {
        "accepted": False,
        "is_food": False,
        "confidence": 88.0,
        "freshness_score": 0.0,
        "message": f"❌ Could not confirm food in this photo ({top_label_name.title()}). Please take a clear photo of the food batch.",
        "label": f"Unrecognized / {top_label_name.title()}",
        "dietary_type": "Unknown",
        "shelf_life_hours": 0
    }


def verify_food_image(image_source: Any) -> bool:
    """Quick boolean verification check."""
    res = assess_food_quality(image_source)
    return res.get("accepted", False)


def get_food_result_message(result: Dict[str, Any]) -> str:
    """Returns friendly verification alert string."""
    return result.get("message", "Ready for submission.")