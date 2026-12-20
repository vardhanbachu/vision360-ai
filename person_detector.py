"""YOLOX COCO person detector. Detects people only, not PPE.

Returns None whenever no usable model exists, so the caller can fall back safely.
"""
import logging, os, threading
import cv2
import numpy as np

log = logging.getLogger(__name__)
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
_sessions, _failed, _lock = {}, set(), threading.Lock()
_active = {"name": "YOLOX"}

def number(name, default):
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default

def model_path():
    """PERSON_MODEL = yolox_tiny | yolox_s (default) | yolox_m | none. PERSON_MODEL_PATH overrides the file."""
    name = os.getenv("PERSON_MODEL", "yolox_s").strip().lower()
    if name == "none":
        return None
    path = os.getenv("PERSON_MODEL_PATH") or os.path.join(MODELS_DIR, os.path.basename(name) + ".onnx")
    if os.path.isfile(path):
        return path
    log.warning("Person model file not found: %s", path)
    return None

def engine_name():
    return _active["name"]

def letterbox(img, size):
    """Resize keeping the aspect ratio, pad bottom/right with 114. Returns (canvas, scale)."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    resized = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:resized.shape[0], :resized.shape[1]] = resized
    return canvas, scale

def decode_yolox(raw, size, scale, conf):
    """Raw YOLOX output (N, 85) -> [((x1, y1, x2, y2), score)] in original-image pixels, person class only."""
    if raw.ndim != 2 or raw.shape[1] != 85:
        raise ValueError("Expected YOLOX COCO output with 85 columns")
    grids, strides = [], []
    for stride in (8, 16, 32):
        count = size // stride
        gx, gy = np.meshgrid(np.arange(count), np.arange(count))
        grids.append(np.stack((gx, gy), axis=2).reshape(-1, 2))
        strides.append(np.full((count * count, 1), stride))
    grids, strides = np.concatenate(grids), np.concatenate(strides)
    if len(grids) != len(raw):
        raise ValueError("Model output does not match its input size")
    scores = raw[:, 4] * raw[:, 5]  # objectness x COCO class 0 (person)
    keep = scores >= conf
    centres = (raw[keep, :2] + grids[keep]) * strides[keep]
    half = np.exp(raw[keep, 2:4]) * strides[keep] / 2
    boxes = np.concatenate((centres - half, centres + half), axis=1) / scale
    return [(b.tolist(), float(s)) for b, s in zip(boxes, scores[keep])]

def nms(boxes, scores, threshold, min_score=0.0):
    """boxes are [x, y, w, h]. Returns kept indices, best score first."""
    if not boxes:
        return []
    kept = cv2.dnn.NMSBoxes(boxes, scores, min_score, threshold)
    return [int(i) for i in np.array(kept).flatten()]

def _session(path):
    with _lock:
        if path not in _sessions:
            import onnxruntime as ort
            _sessions[path] = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        return _sessions[path]

def detect_people(img, confidence=None):
    """Return people as [((x, y, width, height), confidence)], or None if no usable model."""
    path = model_path()
    if not path or path in _failed:
        return None
    confidence = number("PERSON_CONF", 0.35) if confidence is None else confidence
    try:
        net = _session(path)
        info = net.get_inputs()[0]
        size = info.shape[2] if isinstance(info.shape[2], int) else 640
        canvas, scale = letterbox(img, size)  # YOLOX takes BGR, 0-255, no normalisation
        raw = net.run(None, {info.name: canvas.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        found = decode_yolox(raw, size, scale, confidence)
    except Exception:
        log.exception("Person model %s failed; using the fallback detector", path)
        _failed.add(path)
        return None
    _active["name"] = os.path.splitext(os.path.basename(path))[0].upper().replace("_", "-")
    h, w = img.shape[:2]
    boxes, scores = [], []
    for (x1, y1, x2, y2), score in found:
        x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
        if x2 - x1 >= number("PERSON_MIN_SIZE", 8) and y2 - y1 >= number("PERSON_MIN_SIZE", 8):
            boxes.append([x1, y1, x2 - x1, y2 - y1]); scores.append(score)
    return [(tuple(boxes[i]), scores[i]) for i in nms(boxes, scores, number("PERSON_NMS", 0.55))]
