"""Person/PPE detection. A YOLOv8 ONNX PPE model is optional; without it only people are counted."""
import ast, os, re, urllib.request
import cv2
import numpy as np

REQUIRED = [x.strip() for x in os.getenv("REQUIRED_PPE", "helmet,vest").split(",")]
WORDS = {"helmet": ("helmet", "hardhat"), "vest": ("vest",), "gloves": ("glove",), "boots": ("boot", "shoe")}
_session = None

def model_path():
    path, url = os.getenv("PPE_MODEL_PATH"), os.getenv("PPE_MODEL_URL")
    if path and os.path.exists(path):
        return path
    if url:
        if not os.path.exists("/tmp/ppe.onnx"):
            urllib.request.urlretrieve(url, "/tmp/ppe.part")
            os.replace("/tmp/ppe.part", "/tmp/ppe.onnx")
        return "/tmp/ppe.onnx"

def yolo(img, path, conf=0.4):
    global _session
    if _session is None:
        import onnxruntime as ort
        _session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    names = ast.literal_eval(_session.get_modelmeta().custom_metadata_map["names"])
    h, w = img.shape[:2]
    scale = 640 / max(h, w)
    canvas = np.full((640, 640, 3), 114, np.uint8)
    small = cv2.resize(img, (int(w * scale), int(h * scale)))
    canvas[:small.shape[0], :small.shape[1]] = small
    out = _session.run(None, {_session.get_inputs()[0].name: cv2.dnn.blobFromImage(canvas, 1/255, swapRB=True)})[0][0].T
    boxes, scores, ids = [], [], []
    for row in out:
        c = int(row[4:].argmax())
        if row[4 + c] >= conf:
            x, y, bw, bh = row[:4] / scale
            boxes.append([int(x - bw/2), int(y - bh/2), int(bw), int(bh)])
            scores.append(float(row[4 + c])); ids.append(c)
    found = []
    for c in set(ids):
        idx = [i for i, v in enumerate(ids) if v == c]
        for k in np.array(cv2.dnn.NMSBoxes([boxes[i] for i in idx], [scores[i] for i in idx], conf, 0.5)).flatten():
            i = idx[k]
            found.append((re.sub("[^a-z]", "", names[c].lower()), boxes[i], scores[i]))
    return found, [re.sub("[^a-z]", "", n.lower()) for n in names.values()]

def analyze(img):
    path = model_path()
    if path:
        found, classes = yolo(img, path)
        people = [(b, s) for n, b, s in found if n in ("person", "worker")]
        engine = "YOLO PPE model"
    else:
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        s = min(1, 960 / max(img.shape[:2]))
        rects, weights = hog.detectMultiScale(cv2.resize(img, None, fx=s, fy=s), winStride=(8, 8), padding=(8, 8), scale=1.05)
        keep = np.array(cv2.dnn.NMSBoxes([list(map(int, r)) for r in rects], [float(v) for v in np.ravel(weights)], 0.5, 0.4)).flatten() if len(rects) else []
        people = [([int(v / s) for v in rects[i]], None) for i in keep]
        found, classes, engine = [], [], "OpenCV basic person detector (PPE not supported)"
    supported = [k for k, words in WORDS.items() if any(w in c for c in classes for w in words)]
    out, annotated = [], img.copy()
    for (x, y, w, h), score in people:
        ppe = {}
        for item in supported:
            inside = [(n, sc) for n, (a, b, c, d), sc in found
                      if any(k in n for k in WORDS[item]) and x <= a + c/2 <= x + w and y <= b + d/2 <= y + h]
            best = max(inside, key=lambda t: t[1], default=None)
            ppe[item] = "unknown" if not best else "no" if best[0].startswith("no") else "yes"
        states = [ppe.get(i, "unknown") for i in REQUIRED]
        status = "non_compliant" if "no" in states else "compliant" if all(s == "yes" for s in states) else "uncertain"
        color = {"compliant": (60, 140, 30), "non_compliant": (30, 30, 210), "uncertain": (0, 160, 230)}[status]
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        label = status + "".join(f" no-{k}" for k, v in ppe.items() if v == "no")
        cv2.putText(annotated, label, (x, max(15, y - 5)), 0, 0.5, color, 2)
        out.append({"status": status, "ppe": ppe, "confidence": score})
    return {"people": out, "engine": engine, "supported": supported, "image": cv2.imencode(".jpg", annotated)[1].tobytes()}
