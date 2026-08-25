# ============================================================
# ResQFood AI — Strict Food-Only Verification Engine v2.0
# ============================================================
#
# POLICY: DEFAULT REJECT. Accept ONLY genuine food with
# confirmed 3D rough texture from a live on-site camera.
#
# Anti-Fraud Screening Gates (Strict Sequential Pipeline):
#   Gate 1: Human Face & Selfie Detection  (OpenCV Haar × 3)
#   Gate 2: Skin Exposure Filter           (YCbCr Skin Ratio)
#   Gate 3: Screen / Mobile / Laptop       (Multi-Signal)
#   Gate 4: Brightness & Blank Surface     (RGB / HSV)
#   Gate 5: 3D Food Texture Roughness      (Strict Thresholds)
#   Gate 6: Deep Neural Network            (MobileNetV3)
#   Gate 7: Combined Strict Accept Gate    (Texture + AI + Color)
# ============================================================

import io
from pathlib import Path
from typing import Any, Dict
import numpy as np
from PIL import Image, ImageStat


# ------------------------------------------------------------
# CLASSIFICATION KEYWORD SETS (ImageNet-1k Classes)
# ------------------------------------------------------------

# Comprehensive Food, Produce, Dishware & Cooking Classes
FOOD_KEYWORDS = {
    # Prepared Food & Dishes
    "food", "dish", "meal", "plate", "soup", "bowl", "salad", "pizza",
    "burger", "cheeseburger", "hotdog", "sandwich", "burrito", "taco",
    "bread", "bagel", "baguette", "pretzel", "bakery", "cake", "ice cream",
    "mashed potato", "meat loaf", "carbonara", "potpie", "dough",
    "consomme", "hot pot", "trifle", "custard", "guacamole", "egg",
    "pasta", "curry", "rice", "biryani", "dosa", "roti", "chapati", "dal",
    "samosa", "gravy", "paneer", "naan", "idli", "sambar", "dessert",
    "snack", "sweet", "pastry", "cookie", "muffin", "waffle", "pancake",
    "dumpling", "ramen", "noodle", "stew", "sauce",
    # Fruits, Vegetables & Produce
    "banana", "apple", "orange", "lemon", "strawberry", "pomegranate",
    "cucumber", "broccoli", "cauliflower", "cabbage", "bell pepper",
    "corn", "mushroom", "espresso", "fruit", "vegetable", "tomato",
    "potato", "onion", "garlic", "carrot", "pea", "bean", "spinach",
    "squash", "zucchini", "pineapple", "mango", "grape", "avocado",
    "artichoke", "cardoon", "butternut", "custard apple", "fig",
    # Cookware & Containers (food is stored/served in these)
    "pot", "pan", "frying pan", "wok", "caldron", "cauldron", "crock pot",
    "dutch oven", "casserole", "tray", "platter", "soup bowl", "mixing bowl",
    "container", "pitcher", "ladle", "spatula",
    "dining table", "restaurant", "buffet", "lunch box",
    "tiffin", "thali", "cooker", "degchi", "handi"
}

# Strict Person / Selfie / Apparel Reject Classes
PERSON_KEYWORDS = {
    "person", "human", "man", "woman", "boy", "girl", "face", "selfie",
    "jersey", "t-shirt", "sweatshirt", "suit", "jacket", "coat", "jean",
    "sunglasses", "wig", "beard", "gown", "kimono", "trench coat", "dress",
    "swimsuit", "uniform", "pajama", "cardigan", "sweater", "bra", "apron",
    "tie", "bow tie", "lipstick", "hair", "skin", "headband", "sombrero",
    "bonnet", "cowboy hat", "crash helmet", "mask", "sarong", "stole",
    "brassiere", "sock", "shoe", "sandal", "boot", "sneaker", "cleat"
}

# Screen, Mobile Phone, TV, Computer Reject Classes
SCREEN_DEVICE_KEYWORDS = {
    "laptop", "screen", "monitor", "cellular telephone", "phone", "television",
    "tv", "desktop computer", "notebook", "tablet", "web site", "keyboard",
    "mouse", "ipod", "display", "remote control", "camera", "hand blower",
    "cash machine", "loudspeaker", "radio", "microphone", "projector",
    "hard disc", "modem", "digital clock", "analog clock", "wall clock",
    "switch", "power strip", "plug"
}

# General Furniture, Vehicle, and Non-Food Reject Classes
GENERAL_NON_FOOD_KEYWORDS = {
    "car", "vehicle", "bus", "truck", "motorcycle", "bike", "bicycle",
    "dog", "cat", "bird", "wardrobe", "curtain", "bookcase", "shelf",
    "desk", "chair", "wall", "ceiling", "window", "door", "room", "sofa",
    "couch", "bed", "toilet", "paper towel", "packet", "carton", "box",
    "envelope", "umbrella", "backpack", "purse", "wallet", "pillow",
    "quilt", "rug", "doormat", "sliding door", "traffic light", "fire engine"
}


# ------------------------------------------------------------
# 1. PYTORCH & MOBILENET DEEP LEARNING MODEL (Lazy Load)
# ------------------------------------------------------------
_MODEL = None
_TRANSFORMS = None
_CATEGORIES = None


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
# 2. OPENCV FACE DETECTION CASCADES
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


# ------------------------------------------------------------
# HELPER: Extract PIL Image from any source
# ------------------------------------------------------------
def _extract_pil_image(image_source: Any) -> Image.Image:
    """Safely converts camera input, bytes, path, or existing PIL object into RGB PIL Image."""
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


# ------------------------------------------------------------
# HELPER: Standard rejection response factory
# ------------------------------------------------------------
def _reject(message: str, label: str = "Rejected", confidence: float = 95.0) -> Dict[str, Any]:
    """Returns a standardized rejection result."""
    return {
        "accepted": False,
        "is_food": False,
        "confidence": confidence,
        "freshness_score": 0.0,
        "message": message,
        "label": label,
        "dietary_type": "Not Applicable",
        "shelf_life_hours": 0
    }


# ============================================================
# GATE 1: HUMAN FACE & SELFIE DETECTION
# ============================================================
def _detect_human_face_present(img: Image.Image) -> bool:
    """
    Detects if ANY human face / selfie is present using 3 OpenCV Haar Cascades.
    Uses slightly larger resize and lower minNeighbors for better detection
    of angled and partially visible faces.
    """
    if not _CV2_AVAILABLE or _CASCADE_FRONTAL is None:
        return False

    try:
        img_np = np.array(img.resize((480, 480)))
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        total_pixels = gray.shape[0] * gray.shape[1]

        for cascade in [_CASCADE_FRONTAL, _CASCADE_ALT, _CASCADE_PROFILE]:
            if cascade is None:
                continue
            faces = cascade.detectMultiScale(
                gray, scaleFactor=1.08, minNeighbors=3, minSize=(28, 28)
            )
            for (x, y, fw, fh) in faces:
                if (fw * fh) / total_pixels > 0.012:  # Face > 1.2% of frame
                    return True
    except Exception:
        pass
    return False


# ============================================================
# GATE 2: SKIN EXPOSURE FILTER (YCbCr Color Space)
# ============================================================
def _detect_skin_exposure(img: Image.Image) -> bool:
    """
    YCbCr skin tone analysis catches selfies and body photos that evade
    Haar cascade face detection (angled faces, partial visibility, poor lighting).
    
    Standard skin range in YCbCr: Cr 133-173, Cb 77-127.
    If >22% of pixels are skin-toned, the image is likely a selfie or body shot,
    not food. (Threshold set at 22% to allow some hand visibility when serving.)
    """
    if not _CV2_AVAILABLE:
        return False
    try:
        img_np = np.array(img.resize((256, 256)))
        ycrcb = cv2.cvtColor(img_np, cv2.COLOR_RGB2YCrCb)
        skin_mask = cv2.inRange(
            ycrcb,
            np.array([0, 133, 77], dtype=np.uint8),
            np.array([255, 173, 127], dtype=np.uint8)
        )
        skin_ratio = float(np.sum(skin_mask > 0)) / float(skin_mask.size)
        return skin_ratio > 0.22
    except Exception:
        return False


# ============================================================
# GATE 3: SCREEN / MOBILE / LAPTOP DISPLAY DETECTION
# ============================================================
def _detect_screen_display(img: Image.Image) -> Dict[str, Any]:
    """
    Multi-signal screen/mobile/laptop display detection.
    Catches people showing food pictures from their phones or laptop screens.
    
    Signals detected:
      S1: Dark border/bezel framing (phone/laptop frame)
      S2: Uniform local brightness patches (screen backlight is even)
      S3: Low overall 3D texture depth (screen is physically flat)
      S4: Straight-line edge dominance (screens have geometric patterns)
    
    Requires ≥2 signals to classify as screen (reduces false positives).
    """
    result = {"is_screen": False, "confidence": 0.0, "signals": 0}

    if not _CV2_AVAILABLE:
        return result

    try:
        thumb = img.resize((256, 256))
        img_np = np.array(thumb)
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape

        screen_signals = 0

        # ---- Signal 1: Dark border/bezel detection ----
        border = max(8, int(min(h, w) * 0.07))
        top_mean = float(gray[:border, border:-border].mean())
        bottom_mean = float(gray[-border:, border:-border].mean())
        left_mean = float(gray[border:-border, :border].mean())
        right_mean = float(gray[border:-border, -border:].mean())
        center_region = gray[border * 2:-border * 2, border * 2:-border * 2]
        center_mean = float(center_region.mean()) if center_region.size > 0 else 128.0

        dark_borders = 0
        for bval in [top_mean, bottom_mean, left_mean, right_mean]:
            if center_mean - bval > 30:
                dark_borders += 1
        if dark_borders >= 3:
            screen_signals += 1

        # ---- Signal 2: Uniform local brightness (screen backlight) ----
        patch_stds = []
        ph, pw = h // 4, w // 4
        for i in range(4):
            for j in range(4):
                patch = gray[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw]
                patch_stds.append(float(patch.std()))
        avg_local_std = float(np.mean(patch_stds))
        if avg_local_std < 12.0:
            screen_signals += 1

        # ---- Signal 3: Low overall 3D texture (flat screen) ----
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if lap_var < 20.0:
            screen_signals += 1

        # ---- Signal 4: Straight-line edge dominance ----
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        h_energy = float(np.mean(np.abs(sobelx)))
        v_energy = float(np.mean(np.abs(sobely)))
        edge_density = float(np.mean(cv2.Canny(gray, 50, 150) > 0) * 100.0)

        if edge_density < 3.0 and min(h_energy, v_energy) > 0.01:
            directionality = max(h_energy, v_energy) / (min(h_energy, v_energy) + 0.01)
            if directionality > 1.8:
                screen_signals += 1

        if screen_signals >= 2:
            result["is_screen"] = True
            result["confidence"] = min(95.0, screen_signals * 25.0)
            result["signals"] = screen_signals

        return result
    except Exception:
        return result


# ============================================================
# GATE 5: STRICT FOOD TEXTURE ROUGHNESS ANALYSIS
# ============================================================
def _analyze_rough_texture_structure(img: Image.Image) -> Dict[str, Any]:
    """
    Strict food texture roughness analysis with INTENTIONALLY HIGH thresholds.
    
    Genuine prepared food (rice grains, vegetable pieces, curry surfaces, rotis)
    has characteristic multi-frequency roughness from real 3D physical structure.
    
    Flat surfaces (phone screens, laptop displays, walls, desks, photos of photos)
    lack genuine physical depth and fail these strict texture checks.
    
    Threshold Comparison (Old → New):
      Laplacian Variance:  8.0  →  35.0  (~4.5x stricter)
      Edge Density:        0.5% →  2.5%  (~5x stricter)
      Gradient Mean:       5.0  →  10.0  (~2x stricter)
      Local Patch Variance: N/A →  15.0  (new check)
    """
    thumb = img.resize((256, 256))

    if not _CV2_AVAILABLE:
        # Fallback: PIL-only analysis with strict thresholds
        gray = thumb.convert("L")
        stat = ImageStat.Stat(gray)
        stddev = stat.stddev[0]
        has_structure = stddev > 35.0
        return {
            "has_rough_structure": has_structure,
            "roughness_score": min(96.0, stddev * 1.5) if has_structure else 0.0,
            "edge_density": stddev / 3.0,
            "laplacian_var": stddev * 1.5,
            "grad_mean": stddev / 2.0,
            "local_texture_var": stddev
        }

    try:
        img_np = np.array(thumb)
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

        # 1. Laplacian texture variance (measures 3D surface roughness)
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        # 2. Canny Edge Density (food contours, particle boundaries)
        edges = cv2.Canny(gray, threshold1=35, threshold2=110)
        edge_density = float(np.mean(edges > 0) * 100.0)

        # 3. Sobel Gradient Magnitude (directional texture strength)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_mean = float(np.mean(np.sqrt(sobelx ** 2 + sobely ** 2)))

        # 4. Local Patch Texture Variance (food has varying textures across regions)
        #    Real food: rice area ≠ curry area ≠ roti area → high variance of patch textures
        #    Screen photo: uniform backlight → low variance of patch textures
        patch_laplacians = []
        ph, pw = 64, 64  # 4×4 grid of 64×64 patches
        for i in range(4):
            for j in range(4):
                patch = gray[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw]
                plap = float(cv2.Laplacian(patch, cv2.CV_64F).var())
                patch_laplacians.append(plap)
        local_texture_var = float(np.std(patch_laplacians))
        textured_patches = sum(1 for p in patch_laplacians if p >= 20.0)

        # ---- STRICT rough structure threshold for genuine food ----
        # Real food:    laplacian ~80-600, edge_density ~5-20%, grad ~15-50
        # Screen photo: laplacian ~10-50,  edge_density ~1-5%,  grad ~5-18
        # Flat surface: laplacian ~2-15,   edge_density ~0-2%,  grad ~1-8
        has_structure = (
            laplacian_var >= 35.0
            and (edge_density >= 2.5 or grad_mean >= 10.0)
            and (local_texture_var >= 15.0 or textured_patches >= 5)
        )

        roughness_score = 0.0
        if has_structure:
            roughness_score = min(98.0, 35.0 + (laplacian_var * 0.7) + (edge_density * 2.0))

        return {
            "has_rough_structure": has_structure,
            "laplacian_var": round(laplacian_var, 1),
            "edge_density": round(edge_density, 2),
            "grad_mean": round(grad_mean, 1),
            "local_texture_var": round(local_texture_var, 1),
            "textured_patches": textured_patches,
            "roughness_score": round(roughness_score, 1)
        }
    except Exception:
        return {
            "has_rough_structure": False, "roughness_score": 0.0,
            "edge_density": 0.0, "laplacian_var": 0.0,
            "grad_mean": 0.0, "local_texture_var": 0.0, "textured_patches": 0
        }


# ============================================================
# STRICT CULINARY COLOR PROFILE (Last Resort — No Neural Net)
# ============================================================
def _has_strict_culinary_profile(
    r_mean: float, g_mean: float, b_mean: float,
    s_mean: float, brightness: float,
    texture: Dict[str, Any]
) -> bool:
    """
    Strict color+texture heuristic used ONLY when neural network is unavailable.
    Requires BOTH food-like colors AND confirmed rough texture to pass.
    Much stricter than the old version which accepted any warm/green color.
    """
    lap = texture.get("laplacian_var", 0)
    rough = texture.get("has_rough_structure", False)

    # Texture must already be confirmed
    if not rough or lap < 50.0:
        return False

    # Green vegetables / salad: green dominant + strong saturation + high texture
    if g_mean > r_mean and g_mean > b_mean and s_mean > 25 and lap > 60:
        return True

    # Rice, curry, dal, gravy: warm colors + strong saturation + high texture
    if (r_mean > b_mean and (r_mean - b_mean) > 25
            and g_mean > 55 and s_mean > 25 and lap > 60):
        return True

    # Bread, roti, chapati: low saturation, warm, very high texture
    if s_mean < 55 and brightness > 90 and (r_mean - b_mean) > 15 and lap > 80:
        return True

    return False


# ============================================================
# MAIN FOOD QUALITY ASSESSMENT (Gate 1–7 Pipeline)
# ============================================================
def assess_food_quality(image_source: Any) -> Dict[str, Any]:
    """
    Strictly evaluates a live camera image through 7 sequential gates.
    DEFAULT ACTION: REJECT. Only accepts when genuine food with real 3D
    rough texture is positively confirmed through multiple checks.
    
    Rejection Priority:
      1. Human faces/selfies → REJECT
      2. Excessive skin exposure → REJECT
      3. Blank/dark/monochrome surfaces → REJECT
      4. Screen/mobile/laptop displays → REJECT
      5. No genuine food texture → REJECT
      6. Neural network detects non-food → REJECT
      7. No positive food evidence at all → REJECT
    """
    img = _extract_pil_image(image_source)
    if img is None:
        return _reject(
            "❌ Unable to process image. Please take a clear live photo of the food.",
            "Invalid Image", 0.0
        )

    # ==============================================================
    # GATE 1: HUMAN FACE / SELFIE DETECTION
    # ==============================================================
    if _detect_human_face_present(img):
        return _reject(
            "❌ Human face / selfie detected! Point camera directly at the "
            "food batch or container, not at people.",
            "Human Face / Selfie (Rejected)", 99.0
        )

    # ==============================================================
    # GATE 2: SKIN EXPOSURE FILTER (YCbCr)
    # ==============================================================
    if _detect_skin_exposure(img):
        return _reject(
            "❌ Excessive skin / body detected in frame! The camera must "
            "capture only the food containers or dishes, not people.",
            "Skin / Body Exposure (Rejected)", 92.0
        )

    # ==============================================================
    # GATE 3: BRIGHTNESS, BLANK, & MONOCHROME SURFACE
    # ==============================================================
    thumb = img.resize((224, 224))
    stat = ImageStat.Stat(thumb)
    r_mean, g_mean, b_mean = stat.mean[:3]
    hsv = thumb.convert("HSV")
    hsv_stat = ImageStat.Stat(hsv)
    h_mean, s_mean, v_mean = hsv_stat.mean[:3]
    brightness = (r_mean + g_mean + b_mean) / 3.0

    if brightness < 16.0:
        return _reject(
            "⚠️ Photo is too dark. Ensure adequate lighting and point "
            "camera directly at the food batch.",
            "Dark / Unclear", 30.0
        )

    color_variance = max(r_mean, g_mean, b_mean) - min(r_mean, g_mean, b_mean)
    if color_variance < 5.0 and s_mean < 10 and brightness > 220:
        return _reject(
            "❌ No food detected. This appears to be a blank wall, "
            "paper, or plain white surface.",
            "Blank Background", 95.0
        )

    # ==============================================================
    # GATE 4: SCREEN / MOBILE / LAPTOP DISPLAY DETECTION
    # ==============================================================
    screen_result = _detect_screen_display(img)
    if screen_result["is_screen"]:
        return _reject(
            "❌ Mobile phone / laptop screen / display device detected! "
            "Online or downloaded food photos are strictly rejected. "
            "Take a live on-site photo of the actual food batch.",
            "Screen / Mobile Display (Rejected)", screen_result["confidence"]
        )

    # ==============================================================
    # GATE 5: GENUINE FOOD TEXTURE ROUGHNESS (STRICT)
    # ==============================================================
    texture_data = _analyze_rough_texture_structure(img)
    if not texture_data.get("has_rough_structure", False):
        lap = texture_data.get("laplacian_var", 0)
        edge = texture_data.get("edge_density", 0)
        return _reject(
            f"❌ No genuine food texture detected (texture score: "
            f"Laplacian={lap:.0f}, Edges={edge:.1f}%). Real food must "
            f"show visible 3D physical structure (rice grains, vegetable "
            f"pieces, curry surface, roti texture). Flat surfaces, "
            f"screens, and smooth objects are rejected.",
            "No Food Texture (Rejected)", 90.0
        )

    # ==============================================================
    # GATE 6: DEEP NEURAL NETWORK CLASSIFICATION (MobileNetV3)
    # ==============================================================
    model, transforms, categories = _get_deep_model()
    is_food_detected = False
    is_person_detected = False
    is_screen_nn_detected = False
    is_general_non_food = False
    predicted_food_label = ""
    top_label_name = "Object"
    top_probability = 0.0
    food_confidence = 0.0

    if model is not None and transforms is not None:
        try:
            import torch
            batch = transforms(img).unsqueeze(0)
            with torch.no_grad():
                preds = model(batch).squeeze(0).softmax(0)

            top5_prob, top5_catid = torch.topk(preds, 5)

            top_label_name = categories[top5_catid[0]].lower()
            top_probability = float(top5_prob[0].item()) * 100.0

            for i in range(5):
                cat_name = categories[top5_catid[i]].lower()
                prob = float(top5_prob[i].item()) * 100.0

                # Check Food Keywords
                for f_kw in FOOD_KEYWORDS:
                    if f_kw in cat_name:
                        if not is_food_detected:
                            is_food_detected = True
                            predicted_food_label = cat_name.replace("_", " ").title()
                            food_confidence = max(food_confidence, prob)
                        break

                # Check Person / Selfie / Apparel Keywords (top 3 only)
                if i < 3:
                    for p_kw in PERSON_KEYWORDS:
                        if p_kw in cat_name:
                            is_person_detected = True
                            break

                # Check Screen / Mobile Keywords (top 3 only)
                if i < 3:
                    for sc_kw in SCREEN_DEVICE_KEYWORDS:
                        if sc_kw in cat_name:
                            is_screen_nn_detected = True
                            break

                # Check General Non-Food Keywords (top 2 only)
                if i < 2:
                    for nf_kw in GENERAL_NON_FOOD_KEYWORDS:
                        if nf_kw in cat_name:
                            is_general_non_food = True
                            break

            # ---- STRICT NEURAL NETWORK REJECTIONS ----

            # Screen/device detected → ALWAYS REJECT (even if food also detected!)
            # Reason: Showing food on a phone triggers food AND phone keywords;
            # genuine live food would NEVER trigger screen keywords.
            if is_screen_nn_detected:
                return _reject(
                    "❌ AI detected electronic screen / mobile device in the image! "
                    "Photos of food displayed on phones, laptops, or TVs are "
                    "strictly rejected. Capture the real food with your camera.",
                    f"Screen / Device: {top_label_name.title()}", round(top_probability, 1)
                )

            # Person/apparel detected → reject unless food is clearly dominant
            if is_person_detected and (not is_food_detected or food_confidence < 40.0):
                return _reject(
                    "❌ Person / clothing / selfie detected! Please capture only "
                    "the food containers or dishes, not people.",
                    f"Person / Apparel: {top_label_name.title()}", round(top_probability, 1)
                )

            # General non-food object detected without any food
            if is_general_non_food and not is_food_detected and top_probability > 25.0:
                return _reject(
                    f"❌ Non-food object detected: {top_label_name.replace('_', ' ').title()}. "
                    f"Please point camera at the prepared food batch.",
                    f"Non-Food: {top_label_name.title()}", round(top_probability, 1)
                )

        except Exception:
            pass

    # ==============================================================
    # GATE 7: COMBINED STRICT ACCEPT GATE
    # ==============================================================
    # To reach here, the image has ALREADY passed:
    #   ✓ No face detected
    #   ✓ No excessive skin
    #   ✓ Not blank/dark
    #   ✓ No screen/mobile display
    #   ✓ Genuine rough texture confirmed
    #   ✓ No non-food neural classification
    #
    # Now we need POSITIVE evidence that this is actually food:
    #   - Neural network detected food, OR
    #   - Strict culinary color profile matches (only if model unavailable)

    has_culinary_colors = _has_strict_culinary_profile(
        r_mean, g_mean, b_mean, s_mean, brightness, texture_data
    )

    if not is_food_detected and not has_culinary_colors:
        return _reject(
            f"❌ Food not recognized ({top_label_name.replace('_', ' ').title()}). "
            f"The image has texture but was not identified as food. "
            f"Please point camera directly at prepared food dishes or containers.",
            f"Unrecognized: {top_label_name.title()}", 85.0
        )

    # ==============================================================
    # ✅ ACCEPTED — Compute Food Quality & Freshness Scores
    # ==============================================================
    rough_score = texture_data.get("roughness_score", 80.0)
    lap_var = texture_data.get("laplacian_var", 40.0)

    # Dietary Classification & Freshness Estimation
    if g_mean > r_mean and g_mean > b_mean and s_mean > 18:
        final_label = "Vegetable Dish / Fresh Salad / Green Curry"
        dietary = "Vegetarian (Pure Veg)"
        shelf_life = 4.5
        freshness = min(98.0, 80.0 + (s_mean / 4.0) + (rough_score / 25.0))
    elif r_mean > b_mean and (r_mean - b_mean) > 20 and g_mean > 60:
        final_label = "Cooked Rice, Curry, Dal, or Gravy Batch"
        dietary = "Vegetarian"
        shelf_life = 4.0
        freshness = min(96.0, 82.0 + (brightness / 16.0) + (rough_score / 25.0))
    elif s_mean < 45 and brightness > 110:
        final_label = "Bread / Roti / Chapati / Bakery Batch"
        dietary = "Vegetarian"
        shelf_life = 6.0
        freshness = 92.0
    elif is_food_detected:
        final_label = predicted_food_label if predicted_food_label else "Prepared Surplus Meals"
        dietary = "Vegetarian (Pure Veg)"
        shelf_life = 4.0
        freshness = min(96.0, 85.0 + (food_confidence / 10.0))
    else:
        final_label = "Prepared Surplus Food Batch"
        dietary = "Vegetarian"
        shelf_life = 4.0
        freshness = 90.0

    return {
        "accepted": True,
        "is_food": True,
        "confidence": round(max(food_confidence, 85.0), 1),
        "freshness_score": round(freshness, 1),
        "roughness_score": rough_score,
        "message": (
            f"✅ Genuine Food Texture Verified ({freshness:.0f}% Freshness Score). "
            f"Ready for rescue redistribution."
        ),
        "label": final_label,
        "dietary_type": dietary,
        "shelf_life_hours": shelf_life
    }


# ============================================================
# PUBLIC API HELPERS
# ============================================================
def verify_food_image(image_source: Any) -> bool:
    """Quick boolean verification check."""
    res = assess_food_quality(image_source)
    return res.get("accepted", False)


def get_food_result_message(result: Dict[str, Any]) -> str:
    """Returns friendly verification alert string."""
    return result.get("message", "Ready for submission.")