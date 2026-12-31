from fastapi.testclient import TestClient
from app.main import app
c=TestClient(app)
def test_health(): assert c.get("/health").json()["status"]=="ok"
def test_home():
    r=c.get("/"); assert r.status_code==200 and "Let'sign" in r.text
