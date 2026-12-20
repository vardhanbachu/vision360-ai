"""Unit tests for YOLOX decoding, coordinate mapping, NMS, model selection and fallback.
Tests marked 'stand-in' use a fake ONNX session; they check our code, not model accuracy."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np, pytest
import detector, person_detector as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for key in list(os.environ):
        if key.startswith(("PERSON_", "PPE_")):
            monkeypatch.delenv(key)
    pd._failed.clear(); pd._sessions.clear()

def raw_for(box, size, scale, score=0.9):
    """A YOLOX output row (stride 8) that decodes to `box` (x1, y1, x2, y2) in the original image."""
    x1, y1, x2, y2 = (v * scale for v in box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    col, row, n = int(cx // 8), int(cy // 8), size // 8
    raw = np.zeros((sum((size // s) ** 2 for s in (8, 16, 32)), 85), np.float32)
    raw[row * n + col, :6] = [cx / 8 - col, cy / 8 - row, np.log((x2 - x1) / 8), np.log((y2 - y1) / 8), score, 1.0]
    return raw

def test_decode_maps_grid_cell_to_pixels():
    raw = np.zeros((8400, 85), np.float32)
    raw[81, :6] = [0.5, 0.5, np.log(4), np.log(8), 0.9, 0.9]  # stride 8, column 1, row 1
    [(box, score)] = pd.decode_yolox(raw, 640, 0.5, 0.35)
    assert np.allclose(box, [-8, -40, 56, 88]) and score == pytest.approx(0.81)

def test_decode_thresholds_and_rejects_wrong_shapes():
    raw = np.zeros((8400, 85), np.float32); raw[5, 4:6] = [0.5, 0.5]
    assert pd.decode_yolox(raw, 640, 1.0, 0.35) == [] and len(pd.decode_yolox(raw, 640, 1.0, 0.2)) == 1  # score is 0.5 x 0.5
    with pytest.raises(ValueError):
        pd.decode_yolox(np.zeros((8400, 84), np.float32), 640, 0.5, 0.35)
    with pytest.raises(ValueError):
        pd.decode_yolox(np.zeros((100, 85), np.float32), 640, 0.5, 0.35)

@pytest.mark.parametrize("w, h", [(1000, 500), (400, 800), (640, 640), (3000, 40)])
def test_letterbox_keeps_pixels_where_the_scale_says(w, h):
    img = np.zeros((h, w, 3), np.uint8); img[h // 2 - 2:h // 2 + 3, w // 2 - 2:w // 2 + 3] = 255
    canvas, scale = pd.letterbox(img, 640)
    assert canvas.shape == (640, 640, 3) and canvas[int(h / 2 * scale), int(w / 2 * scale)].min() > 200
    assert (canvas[-1, -1] == 114).all() or (w == h)

def test_nms_removes_duplicates_but_keeps_people_behind_others():
    boxes = [[0, 0, 100, 300], [3, 2, 100, 300], [20, 20, 50, 150], [400, 0, 100, 300]]
    kept = pd.nms(boxes, [0.9, 0.8, 0.6, 0.7], 0.55)
    assert 0 in kept and 1 not in kept and 3 in kept and 2 in kept and pd.nms([], [], 0.5) == []

class FakeNet:  # stand-in for an ONNX session
    def __init__(self, raw, size=640): self.raw, self.size = raw, size
    def get_inputs(self): return [type("I", (), {"name": "images", "shape": [1, 3, self.size, self.size]})()]
    def run(self, *_): return [self.raw[None]]

def test_end_to_end_coordinates_on_a_wide_image(monkeypatch, tmp_path):  # stand-in
    model = tmp_path / "yolox_s.onnx"; model.write_bytes(b"x")
    monkeypatch.setenv("PERSON_MODEL_PATH", str(model))
    img = np.zeros((500, 1000, 3), np.uint8)
    truth = (200, 100, 300, 400)
    monkeypatch.setattr(pd, "_session", lambda path: FakeNet(raw_for(truth, 640, 0.64)))
    [((x, y, w, h), score)] = pd.detect_people(img)
    assert (x, y, x + w, y + h) == pytest.approx(truth, abs=8) and score == pytest.approx(0.9)

def test_model_selection(monkeypatch, tmp_path):
    monkeypatch.setattr(pd, "MODELS_DIR", str(tmp_path))
    assert pd.model_path() is None                       # nothing downloaded
    for name in ("yolox_s", "yolox_tiny"):
        (tmp_path / f"{name}.onnx").write_bytes(b"x")
    assert pd.model_path().endswith("yolox_s.onnx")      # default
    monkeypatch.setenv("PERSON_MODEL", "yolox_tiny");  assert pd.model_path().endswith("yolox_tiny.onnx")
    monkeypatch.setenv("PERSON_MODEL", "yolox_m");     assert pd.model_path() is None
    monkeypatch.setenv("PERSON_MODEL", "none");        assert pd.model_path() is None
    monkeypatch.setenv("PERSON_MODEL", "yolox_s"); monkeypatch.setenv("PERSON_MODEL_PATH", str(tmp_path / "missing.onnx"))
    assert pd.model_path() is None
    monkeypatch.setenv("PERSON_MODEL", "../../etc/passwd");  assert pd.model_path() is None

def test_corrupt_model_falls_back_without_raising(monkeypatch, tmp_path):
    bad = tmp_path / "yolox_s.onnx"; bad.write_text("not a model")
    monkeypatch.setenv("PERSON_MODEL_PATH", str(bad))
    img = np.zeros((300, 300, 3), np.uint8)
    assert pd.detect_people(img) is None and str(bad) in pd._failed
    assert pd.detect_people(img) is None                 # not retried
    result = detector.analyze(img)
    assert "HOG" in result["engine"] and result["people"] == []

def test_wrong_output_shape_marks_model_unusable(monkeypatch, tmp_path):  # stand-in
    model = tmp_path / "yolox_s.onnx"; model.write_bytes(b"x"); monkeypatch.setenv("PERSON_MODEL_PATH", str(model))
    monkeypatch.setattr(pd, "_session", lambda path: FakeNet(np.zeros((8400, 7), np.float32)))
    assert pd.detect_people(np.zeros((100, 100, 3), np.uint8)) is None

def test_tiny_boxes_are_dropped(monkeypatch, tmp_path):  # stand-in
    model = tmp_path / "yolox_s.onnx"; model.write_bytes(b"x"); monkeypatch.setenv("PERSON_MODEL_PATH", str(model))
    monkeypatch.setattr(pd, "_session", lambda path: FakeNet(raw_for((100, 100, 104, 106), 640, 1.0)))
    assert pd.detect_people(np.zeros((640, 640, 3), np.uint8)) == []

def test_real_model_on_real_footage(monkeypatch):
    video, model = os.path.join(ROOT, "models", "vtest.avi"), os.path.join(ROOT, "models", "yolox_s.onnx")
    if not (os.path.exists(video) and os.path.exists(model)):
        pytest.skip("download models/yolox_s.onnx and models/vtest.avi (see the patch notes)")
    cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, 600); frame = cap.read()[1]
    result = detector.analyze(frame)
    assert 6 <= len(result["people"]) <= 8 and result["engine"].startswith("YOLOX-S")  # six people are visible
    assert all(p["status"] == "uncertain" and p["ppe"] == {} for p in result["people"])
