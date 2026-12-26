import io
import cv2
import numpy as np
from PIL import Image, ImageOps

LABELS = ["Fresh", "Slightly Spoiled", "Spoiled"]
FOLDERS = ["fresh", "slightly_spoiled", "spoiled"]
FRUITS = ["apple", "banana", "orange"]

def decode(raw):
    if len(raw) > 8 * 1024**2:
        raise ValueError("Maximum file size is 8 MB.")
    with Image.open(io.BytesIO(raw)) as img:
        if img.format not in ("JPEG", "PNG") or img.width * img.height > 16000000:
            raise ValueError("Use a JPG or PNG up to 16 megapixels.")
        rgb = np.array(ImageOps.exif_transpose(img).convert("RGB"))
    return cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)

def decision(scores, threshold):
    index = int(np.argmax(scores))
    if scores[index] < threshold:
        return "Uncertain", "Retake in daylight with one fruit filling the frame."
    return LABELS[index], [
        "Inspect manually before use. Refrigerate pre-cut produce promptly.",
        "Set aside for inspection now. Discard if rotten. A photo cannot establish safety.",
        "Separate from other produce. Discard visibly rotten fruit."
    ][index]


def quality(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    warnings = []
    if gray.mean() < 50 or gray.mean() > 220:
        warnings.append("Try softer, even lighting.")
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 65:
        warnings.append("Low detail or possible blur. Check focus.")
    return warnings


def validate_meta(meta):
    if not isinstance(meta, dict) or not {"fruits", "labels", "threshold", "digest"} <= meta.keys():
        raise ValueError("Missing frozen run metadata.")
    fruits = meta["fruits"]
    if (meta["labels"] != LABELS or not isinstance(fruits, list) or not fruits
            or any(f not in FRUITS for f in fruits)
            or len(set(fruits)) != len(fruits)
            or meta["threshold"] not in [.5, .6, .7, .8]):
        raise ValueError("Incompatible label order, fruit list or cutoff.")
    return meta


def queue(rows, retakes=False):
    order = {"Spoiled": 0, "Slightly Spoiled": 1, "Fresh": 2, "Uncertain": 3}
    pending = [r for r in rows if not r["reviewed"]
               and (r["result"] == "Uncertain") == retakes]
    return sorted(pending, key=lambda r: order[r["result"]])
