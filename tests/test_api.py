from fastapi.testclient import TestClient

from signsense.server import app


def test_health_and_text_to_sign():
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["translation_engine"] == "dictionary"

        res = client.post("/api/text-to-sign", json={"text": "Hello, what is your name?"})
        assert res.status_code == 200
        body = res.json()
        assert body["gloss"] == "HELLO YOUR NAME WHAT"
        assert body["engine"] == "dictionary"
        assert len(body["tokens"]) == 4


def test_index_served():
    with TestClient(app) as client:
        assert "SignSense" in client.get("/").text


def test_websocket_actions():
    with TestClient(app) as client, client.websocket_connect("/ws/sign") as ws:
        ws.send_json({"action": "clear"})
        assert ws.receive_json() == {"type": "sentence", "sentence": ""}


def test_empty_text_rejected():
    with TestClient(app) as client:
        assert client.post("/api/text-to-sign", json={"text": ""}).status_code == 422
