import io, os, sys
os.environ["DATABASE_URL"] = "sqlite://"
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import cv2, numpy as np
from app import app

def client(org):
    app.config["WTF_CSRF_ENABLED"] = False
    c = app.test_client()
    c.post("/register", data={"org": org, "email": f"{org}@x.com", "password": "password123"})
    return c

def test_flow_and_isolation():
    a, b = client("a"), client("b")
    a.post("/sites", data={"name": "Site A"})
    img = cv2.imencode(".png", np.zeros((300, 300, 3), np.uint8))[1].tobytes()
    r = a.post("/analyze", data={"site_id": 1, "file": (io.BytesIO(img), "t.png")})
    assert r.status_code == 302 and "/reports/1" in r.location
    assert a.get("/").status_code == 200 and a.get("/reports/1").status_code == 200
    assert a.get("/reports/1.pdf").data.startswith(b"%PDF")
    assert b.get("/reports/1").status_code == 404
    assert b.get("/evidence/analysis/1").status_code == 404
    bad = a.post("/analyze", data={"site_id": 1, "file": (io.BytesIO(b"x"), "t.exe")}, follow_redirects=True)
    assert b"Analysis failed" in bad.data
