"""PPE label parsing and person matching. Boxes are hand-made inputs to our logic, not model output."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pytest
import detector, person_detector as pd

PERSON = (0, 0, 100, 300)
HEAD, TORSO, FEET = [30, 5, 40, 35], [30, 100, 40, 60], [30, 255, 40, 40]

@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for key in list(os.environ):
        if key.startswith(("PERSON_", "PPE_")):
            monkeypatch.delenv(key)

def check(found, item="helmet", people=(PERSON,)):
    return detector.assign_ppe(list(people), found, [item])

@pytest.mark.parametrize("item, name", [(i, n) for i, names in detector.ALIASES.items() for n in names])
def test_every_supported_label_form(item, name):
    for label in (name, "with_" + name, "wearing-" + name.upper()):
        assert detector.parse_label(label) == (item, "yes"), label
    for label in ("no_" + name, "NO-" + name, "without " + name, "missing_" + name, name + "_missing"):
        assert detector.parse_label(label) == (item, "no"), label

@pytest.mark.parametrize("label", ["withouthelmet", "nohelmet", "helmet_missing", "NO-Hardhat", "no_safety_helmet"])
def test_missing_helmet_labels(label):
    assert check([(label, HEAD, 0.9)]) == [{"helmet": "no"}]

@pytest.mark.parametrize("label", ["head", "person", "harvest", "investor", "no", "without", "shoes", "mask", "helmet_vest", "", None])
def test_unrecognised_labels_are_ignored(label):
    assert detector.parse_label(label) is None
    assert check([(label or "", HEAD, 0.99)]) == [{"helmet": "unknown"}]

@pytest.mark.parametrize("box, item, expected", [
    (HEAD, "helmet", "yes"), (TORSO, "helmet", "unknown"), (FEET, "helmet", "unknown"),
    (TORSO, "vest", "yes"), (HEAD, "vest", "unknown"), (FEET, "boots", "yes"), (HEAD, "boots", "unknown"),
])
def test_body_region_matching(box, item, expected):
    label = {"helmet": "hardhat", "vest": "safetyvest", "boots": "boots"}[item]
    assert check([(label, box, 0.9)], item) == [{item: expected}]

def test_box_outside_the_person_is_ignored():
    assert check([("hardhat", [400, 5, 40, 35], 0.9)]) == [{"helmet": "unknown"}]

@pytest.mark.parametrize("scores", [(0.9, 0.9), (0.99, 0.5), (0.5, 0.99), (0.5, 0.45)])
def test_conflicting_detections_stay_unknown(scores):
    found = [("hardhat", HEAD, scores[0]), ("withouthelmet", HEAD, scores[1])]
    assert check(found) == [{"helmet": "unknown"}]

def test_agreeing_synonyms_are_fine():
    assert check([("nohelmet", HEAD, 0.7), ("withouthelmet", HEAD, 0.9)]) == [{"helmet": "no"}]

def test_violations_need_more_confidence_than_compliance():
    assert check([("nohelmet", HEAD, 0.55)]) == [{"helmet": "unknown"}]      # below PPE_VIOLATION_CONF 0.6
    assert check([("hardhat", HEAD, 0.55)]) == [{"helmet": "yes"}]
    assert check([("nohelmet", HEAD, 0.65)]) == [{"helmet": "no"}]

def test_one_ppe_box_never_serves_two_overlapping_people():
    people = [PERSON, (10, 0, 100, 300)]
    assert check([("safetyvest", [40, 100, 40, 60], 0.9)], "vest", people) == [{"vest": "unknown"}] * 2
    assert check([("safetyvest", [0, 100, 10, 60], 0.9)], "vest", people) == [{"vest": "yes"}, {"vest": "unknown"}]  # only inside the first person

def test_small_people_are_not_classified():
    assert detector.assign_ppe([(0, 0, 20, 40)], [("hardhat", [5, 2, 10, 8], 0.9)], ["helmet"]) == [{"helmet": "unknown"}]

def test_unsupported_items_are_not_reported():
    assert detector.assign_ppe([PERSON], [("hardhat", HEAD, 0.9)], []) == [{}]
    assert detector.supported_items(["person", "head", "NO-Safety Vest", "withouthelmet"]) == ["helmet", "vest"]
    assert detector.supported_items(["person", "head"]) == []

def test_status_never_compliant_without_every_required_item():
    assert detector.status_of({}) == "uncertain"
    assert detector.status_of({"helmet": "yes"}) == "uncertain"
    assert detector.status_of({"helmet": "yes", "vest": "unknown"}) == "uncertain"
    assert detector.status_of({"helmet": "yes", "vest": "yes"}) == "compliant"
    assert detector.status_of({"helmet": "no", "vest": "unknown"}) == "non_compliant"

class FakeNet:  # stand-in ONNX session for the PPE model
    def __init__(self, shape, names="{0: 'person', 1: 'Hardhat'}"):
        self.shape, self.names = shape, names
    def get_modelmeta(self): return type("M", (), {"custom_metadata_map": {"names": self.names} if self.names else {}})()
    def get_inputs(self): return [type("I", (), {"name": "images"})()]
    def run(self, *_): return [np.zeros((1,) + self.shape, np.float32)]

@pytest.mark.parametrize("shape, names, message", [((5, 8400), "{0: 'person', 1: 'Hardhat'}", "YOLOv8"),
                                                    ((8400, 7), "{0: 'person', 1: 'Hardhat'}", "YOLOv8"),
                                                    ((6, 8400), None, "class names")])
def test_ppe_model_validation(monkeypatch, shape, names, message):
    monkeypatch.setattr(detector, "_session", lambda path: FakeNet(shape, names))
    with pytest.raises(ValueError, match=message):
        detector.yolo(np.zeros((100, 100, 3), np.uint8), "x.onnx")

def test_ppe_model_that_cannot_load_means_unknown_everywhere(monkeypatch):
    monkeypatch.setattr(detector, "model_path", lambda: "/nonexistent.onnx")
    monkeypatch.setattr(pd, "detect_people", lambda img: [((50, 20, 80, 240), 0.9)])
    result = detector.analyze(np.zeros((300, 300, 3), np.uint8))
    assert result["engine"].endswith("(PPE model failed)") and result["supported"] == []
    assert [p["status"] for p in result["people"]] == ["uncertain"] and result["people"][0]["ppe"] == {}

def test_result_keeps_existing_keys_and_adds_new_ones(monkeypatch):
    monkeypatch.setattr(pd, "detect_people", lambda img: [((50, 20, 80, 240), 0.9)])
    result = detector.analyze(np.zeros((300, 300, 3), np.uint8))
    assert set(result) == {"people", "engine", "supported", "image"}
    assert {"status", "ppe", "confidence"} <= set(result["people"][0]) and result["people"][0]["number"] == 1
    assert result["engine"] == pd.engine_name() + " (PPE model unavailable)" or "(PPE model unavailable)" in result["engine"]
