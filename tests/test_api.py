from fastapi.testclient import TestClient

from slm_platform.serving.app import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_generate() -> None:
    response = client.post("/v1/generate", json={"prompt": "Hello"})
    assert response.status_code == 200
    assert response.json()["model"] == "baseline"


def test_generate_rejects_empty_prompt() -> None:
    response = client.post("/v1/generate", json={"prompt": ""})
    assert response.status_code == 422
