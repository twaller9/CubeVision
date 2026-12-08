"""Authentication: with CUBEVISION_AUTH_TOKEN set nothing answers without it."""
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from cubevision import server
from cubevision.server import app

TOKEN = "test-token-0123456789abcdef"


@pytest.fixture
def locked(monkeypatch):
    monkeypatch.setattr(server, "AUTH_TOKEN", TOKEN)
    return TestClient(app)


def test_open_when_no_token_is_configured():
    c = TestClient(app)
    assert c.get("/api/auth").json() == {"required": False, "ok": True}
    assert c.get("/api/open1").status_code == 200


def test_every_http_route_needs_the_token(locked):
    c = locked
    assert c.get("/health").json() == {"ok": True}                                 # for uptime checks
    assert c.get("/api/auth").json() == {"required": True, "ok": False}
    assert c.get("/api/auth", headers={"Authorization": "Bearer nope"}).json()["ok"] is False
    assert c.get("/api/auth", headers={"Authorization": f"Bearer {TOKEN}"}).json() == {"required": True, "ok": True}
    assert c.get(f"/api/auth?token={TOKEN}").json()["ok"] is True
    # every registered HTTP route except the two open ones answers 401 without the token
    checked = 0
    for route in app.routes:
        methods = getattr(route, "methods", None)
        path = getattr(route, "path", "")
        if not methods or path in server.AUTH_OPEN or path.startswith(("/docs", "/redoc", "/openapi")):
            continue
        url = path.replace("{session}", "a1").replace("{path:path}", "x")
        for m in methods - {"HEAD", "OPTIONS"}:
            r = c.request(m, url)
            assert r.status_code == 401 and r.json() == {"error": "unauthorized"}, (m, path, r.status_code)
            checked += 1
    assert checked >= 15
    for path in ("/docs", "/openapi.json", "/api/vision/debug.jpg", "/api/diag", "/"):
        assert c.get(path).status_code == 401, path
    assert c.get("/api/diag", headers={"Authorization": "Bearer " + TOKEN[:-1]}).status_code == 401
    # with the token (header or query) things work
    assert c.get("/api/a1", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200
    assert c.get(f"/api/a1?token={TOKEN}").status_code == 200
    assert c.post("/api/a1/simulate", json={"action": "scramble"},
                  headers={"Authorization": f"Bearer {TOKEN}"}).json()["snapshot"]["phase"] == "solving"


def test_both_websockets_need_the_token(locked):
    c = locked
    for path in ("/ws/viewer?session=a2", "/ws/device?session=a2", "/ws/viewer?session=a2&token=wrong"):
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect(path):
                pass
    with c.websocket_connect(f"/ws/viewer?session=a2&token={TOKEN}") as view:
        assert "snapshot" in view.receive_json()
    with c.websocket_connect("/ws/device?session=a2", headers={"Authorization": f"Bearer {TOKEN}"}) as dev:
        dev.send_json({"type": "hello"})
        assert dev.receive_json()["type"] == "welcome"


def test_cors_preflight_and_401_are_readable_by_the_web_app(locked):
    c = locked
    r = c.options("/api/a3/simulate", headers={"Origin": "https://cube.example.com",
                                               "Access-Control-Request-Method": "POST",
                                               "Access-Control-Request-Headers": "authorization,content-type"})
    assert r.status_code == 200 and "authorization" in r.headers["access-control-allow-headers"].lower()
    r = c.get("/api/a3", headers={"Origin": "https://cube.example.com"})
    assert r.status_code == 401 and r.headers.get("access-control-allow-origin") == "*"


def test_built_web_app_is_public_but_the_api_stays_locked(locked, monkeypatch, tmp_path):
    (tmp_path / "_nuxt").mkdir()
    (tmp_path / "index.html").write_text("<html>app</html>")
    (tmp_path / "_nuxt" / "a.js").write_text("console.log(1)")
    (tmp_path.parent / "secret.txt").write_text("nope")
    monkeypatch.setattr(server, "WEB_DIR", tmp_path.resolve())
    c = locked
    assert c.get("/").text == "<html>app</html>"                       # the page loads without a token
    assert c.get("/_nuxt/a.js").status_code == 200
    assert c.get("/some/app/route").text == "<html>app</html>"         # the app's own routes
    for path in ("/api/default", "/api/diag", "/api/vision/debug.jpg", "/docs", "/openapi.json", "/dashboard"):
        assert c.get(path).status_code == 401, path
    assert c.get("/..%2Fsecret.txt").status_code in (401, 404)          # no climbing out
    assert c.get("/missing.js").status_code == 401                      # not a file: treated like the API
    assert c.post("/", json={}).status_code == 401
