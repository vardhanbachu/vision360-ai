"""Only a clear 'no' creates an incident. PPE evidence below is a stand-in for a model, not real output."""
import io, os, sys
os.environ["DATABASE_URL"] = "sqlite://"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np, pytest
import app as flask_app, detector, person_detector as pd

PERSON = ((100, 50, 200, 400), 0.9)

@pytest.fixture
def client(monkeypatch):
    for key in list(os.environ):
        if key.startswith(("PERSON_", "PPE_")):
            monkeypatch.delenv(key)
    monkeypatch.setattr(pd, "detect_people", lambda img: [PERSON])
    flask_app.app.config["WTF_CSRF_ENABLED"] = False
    with flask_app.app.app_context():
        flask_app.db.drop_all(); flask_app.db.create_all()
    c = flask_app.app.test_client()
    c.post("/register", data={"org": "inc", "email": "i@x.com", "password": "password123"})
    c.post("/sites", data={"name": "Site"})
    return c

def run(client, monkeypatch, found, classes=("person", "hardhat", "nohardhat", "safetyvest", "nosafetyvest")):
    monkeypatch.setattr(detector, "model_path", lambda: "stand-in")
    monkeypatch.setattr(detector, "yolo", lambda img, path, conf=None: (found, list(classes)))
    png = cv2.imencode(".png", np.zeros((600, 800, 3), np.uint8))[1].tobytes()
    client.post("/analyze", data={"site_id": 1, "file": (io.BytesIO(png), "t.png")})
    with flask_app.app.app_context():
        return [i.title for i in flask_app.Incident.query]

HEAD, TORSO = [170, 60, 60, 50], [170, 200, 60, 80]

def test_no_ppe_model_creates_no_incident(client):
    png = cv2.imencode(".png", np.zeros((600, 800, 3), np.uint8))[1].tobytes()
    client.post("/analyze", data={"site_id": 1, "file": (io.BytesIO(png), "t.png")})
    with flask_app.app.app_context():
        a = flask_app.Analysis.query.one()
        assert (a.total, a.compliant, a.non_compliant, a.uncertain) == (1, 0, 0, 1)
        assert flask_app.Incident.query.count() == 0

@pytest.mark.parametrize("found", [
    [],                                                     # model saw nothing
    [("nohardhat", HEAD, 0.55)],                            # below the violation threshold
    [("hardhat", HEAD, 0.9), ("nohardhat", HEAD, 0.9)],     # conflict
    [("nohardhat", TORSO, 0.9)],                            # wrong body region
    [("head", HEAD, 0.99)],                                 # unrecognised label
    [("withouthelmet", [700, 5, 40, 40], 0.99)],            # outside the person
])
def test_unknown_results_never_create_incidents(client, monkeypatch, found):
    assert run(client, monkeypatch, found) == []

def test_clear_missing_helmet_creates_one_incident(client, monkeypatch):
    assert run(client, monkeypatch, [("nohardhat", HEAD, 0.9), ("safetyvest", TORSO, 0.9)]) == ["Possible missing helmet (1)"]

def test_compliant_person_creates_no_incident(client, monkeypatch):
    assert run(client, monkeypatch, [("hardhat", HEAD, 0.9), ("safetyvest", TORSO, 0.9)]) == []
    with flask_app.app.app_context():
        assert flask_app.Analysis.query.one().compliant == 1
