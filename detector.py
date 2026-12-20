"""People and PPE detection. Person boxes come from YOLOX (person_detector.py), PPE from an optional YOLOv8 ONNX model.

Without a PPE model nobody is ever reported as compliant or non-compliant.
"""
import ast, logging, os, re, threading, urllib.request
import cv2
import numpy as np
import person_detector

log = logging.getLogger(__name__)
REQUIRED = [x.strip() for x in os.getenv("REQUIRED_PPE", "helmet,vest").split(",")]
# Exact label names only. Anything not listed is ignored, so it can never raise an alert.
ALIASES = {
    "helmet": ("helmet", "hardhat", "safetyhelmet"),
    "vest": ("vest", "safetyvest", "reflectivevest", "hivis", "hivisvest", "highvisibilityvest"),
    "gloves": ("glove", "gloves", "safetygloves"),
    "boots": ("boot", "boots", "safetyboot", "safetyboots", "safetyshoe", "safetyshoes"),
}
LABELS = {}
for _item, _names in ALIASES.items():
    for _name in _names:
        for _label in (_name, "with" + _name, "wearing" + _name):
            LABELS[_label] = (_item, "yes")
        for _label in ("no" + _name, "without" + _name, "missing" + _name, _name + "missing"):
            LABELS[_label] = (_item, "no")
# vertical part of a person box (0 = top, 1 = bottom) where each item can be worn
REGION = {"helmet": (-0.1, 0.35), "vest": (0.15, 0.75), "gloves": (0.2, 1.0), "boots": (0.7, 1.05)}
_sessions, _lock = {}, threading.Lock()

def number(name, default):
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default

def parse_label(name):
    """'NO-Hardhat' -> ('helmet', 'no'). Unrecognised names -> None."""
    return LABELS.get(re.sub("[^a-z]", "", str(name).lower()))

def supported_items(classes):
    found = {parsed[0] for parsed in map(parse_label, classes) if parsed}
    return [item for item in ALIASES if item in found]

def status_of(ppe):
    states = [ppe.get(item, "unknown") for item in REQUIRED]
    return "non_compliant" if "no" in states else "compliant" if all(s == "yes" for s in states) else "uncertain"

def model_path():
    path, url = os.getenv("PPE_MODEL_PATH"), os.getenv("PPE_MODEL_URL")
    if path and os.path.exists(path):
        return path
    if url:
        try:
            if not os.path.exists("/tmp/ppe.onnx"):
                urllib.request.urlretrieve(url, "/tmp/ppe.part")
                os.replace("/tmp/ppe.part", "/tmp/ppe.onnx")
            return "/tmp/ppe.onnx"
        except Exception:
            log.exception("PPE model download failed")

def _session(path):
    with _lock:  # one session per file, so changing the path loads the new model
        if path not in _sessions:
            import onnxruntime as ort
            _sessions[path] = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        return _sessions[path]

def yolo(img, path, conf=None):
    """Run YOLOv8 PPE detection using direct 640x640 resizing."""
    conf = number("PPE_CONF", 0.5) if conf is None else conf
    net = _session(path)

    meta = net.get_modelmeta().custom_metadata_map
    if "names" not in meta:
        raise ValueError("The PPE model has no class names in its metadata")

    names = {
        int(k): re.sub("[^a-z]", "", v.lower())
        for k, v in ast.literal_eval(meta["names"]).items()
    }

    h, w = img.shape[:2]
    resized = cv2.resize(img, (640, 640))
    blob = cv2.dnn.blobFromImage(
        resized, 1 / 255.0, (640, 640), swapRB=True, crop=False
    )

    out = net.run(None, {net.get_inputs()[0].name: blob})[0][0]

    if out.ndim != 2 or out.shape[0] != 4 + len(names):
        raise ValueError(
            "The PPE model must be a YOLOv8 detection export without built-in NMS"
        )

    boxes, scores, ids = [], [], []

    for row in out.T:
        c = int(row[4:].argmax())
        score = float(row[4 + c])

        if score < conf:
            continue

        cx, cy, bw, bh = row[:4]

        x1 = max(0, int((cx - bw / 2) * w / 640))
        y1 = max(0, int((cy - bh / 2) * h / 640))
        x2 = min(w, int((cx + bw / 2) * w / 640))
        y2 = min(h, int((cy + bh / 2) * h / 640))

        if x2 <= x1 or y2 <= y1:
            continue

        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(score)
        ids.append(c)

    found = []

    for c in set(ids):
        idx = [i for i, value in enumerate(ids) if value == c]
        keep = person_detector.nms(
            [boxes[i] for i in idx],
            [scores[i] for i in idx],
            0.5
        )

        for k in keep:
            found.append((names[c], boxes[idx[k]], scores[idx[k]]))

    return found, list(names.values())

def assign_ppe(people, found, supported):
    """people: [x, y, w, h] boxes. found: [(label, [x, y, w, h], score)]. Returns one {item: yes|no|unknown} per person.

    A PPE box is given to at most one person and only if it sits where that item is worn. Missing,
    ambiguous, conflicting or low-confidence evidence stays 'unknown'.
    """
    votes = [{} for _ in people]
    for label, (bx, by, bw, bh), score in found:
        item, answer = parse_label(label) or (None, None)
        if item not in supported:
            continue
        cx, cy = bx + bw / 2, by + bh / 2
        low, high = REGION[item]
        near = sorted((abs(cx - (px + pw / 2)) / pw, i) for i, (px, py, pw, ph) in enumerate(people)
                      if px <= cx <= px + pw and py + low * ph <= cy <= py + high * ph)
        if near and (len(near) == 1 or near[1][0] - near[0][0] >= 0.15):  # ambiguous: neither person
            side = votes[near[0][1]].setdefault(item, {})
            side[answer] = max(score, side.get(answer, 0))
    result = []
    for (px, py, pw, ph), vote in zip(people, votes):
        ppe = {}
        for item in supported:
            side = vote.get(item, {})
            answer = next(iter(side)) if len(side) == 1 else None  # both yes and no seen: never guess
            needed = number("PPE_VIOLATION_CONF", 0.6) if answer == "no" else number("PPE_CONF", 0.5)
            ppe[item] = answer if answer and ph >= number("PPE_MIN_PERSON_HEIGHT", 60) and side[answer] >= needed else "unknown"
        result.append(ppe)
    return result

def run_hog(img):
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    s = min(1, 960 / max(img.shape[:2]))
    rects, weights = hog.detectMultiScale(cv2.resize(img, None, fx=s, fy=s), winStride=(8, 8), padding=(8, 8), scale=1.05)
    if not len(rects):
        return []
    keep = person_detector.nms([list(map(int, r)) for r in rects], [float(v) for v in np.ravel(weights)], 0.4, 0.5)
    return [(tuple(int(v / s) for v in rects[i]), None) for i in keep]

def analyze(img):
    people = person_detector.detect_people(img)
    found, classes, ppe_state, path = [], [], "unavailable", model_path()
    if path:
        try:
            found, classes = yolo(img, path)
            ppe_state = "ok"
        except Exception:
            log.exception("PPE model failed; PPE results are unknown")
            ppe_state = "failed"
    if people is not None:
        engine = person_detector.engine_name()
    elif ppe_state == "ok":
        people, engine = [(tuple(b), s) for n, b, s in found if n in ("person", "worker")], "YOLO PPE model (person class)"
    else:
        people, engine = run_hog(img), "OpenCV HOG fallback"
    supported = supported_items(classes) if ppe_state == "ok" else []
    engine += {"ok": " + PPE model", "failed": " (PPE model failed)", "unavailable": " (PPE model unavailable)"}[ppe_state]
    boxes = [tuple(int(v) for v in b) for b, _ in people]
    out, annotated = [], img.copy()
    for n, ((x, y, w, h), (_, score), ppe) in enumerate(zip(boxes, people, assign_ppe(boxes, found, supported)), 1):
        status = status_of(ppe)
        color = {"compliant": (60, 140, 30), "non_compliant": (30, 30, 210), "uncertain": (0, 160, 230)}[status]
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        label = f"#{n}" + (f" {score:.2f}" if score is not None else "") + "".join(f" no-{k}" for k, v in ppe.items() if v == "no")
        cv2.putText(annotated, label, (x, max(15, y - 5)), 0, 0.5, color, 2)
        out.append({"number": n, "box": (x, y, w, h), "status": status, "ppe": ppe, "confidence": score})
    for thickness, color in ((4, (0, 0, 0)), (1, (255, 255, 255))):
        cv2.putText(annotated, f"People detected: {len(out)} | {engine}", (8, 22), 0, 0.6, color, thickness, cv2.LINE_AA)
    return {"people": out, "engine": engine[:100], "supported": supported, "image": cv2.imencode(".jpg", annotated)[1].tobytes()}
