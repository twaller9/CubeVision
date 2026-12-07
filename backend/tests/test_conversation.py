from fastapi.testclient import TestClient

from cubevision.agent import Agent, describe
from cubevision.conversation import ConversationStore, store
from cubevision.server import app


def test_store_persists_and_reloads(tmp_path):
    s = ConversationStore(tmp_path)
    s.add("a/b", "user", "hello", "transcript")
    s.record_events("a/b", [{"type": "step", "say": "right up"}, {"type": "listening"}])
    again = ConversationStore(tmp_path)
    hist = again.history("a/b")
    assert [(r["id"], r["role"], r["text"]) for r in hist] == [(1, "user", "hello"), (2, "agent", "right up")]
    assert again.add("a/b", "user", "next")["id"] == 3
    again.clear("a/b")
    assert ConversationStore(tmp_path).history("a/b") == []


def test_events_tagged_with_utterance(tmp_path):
    s = ConversationStore(tmp_path)
    evs = [{"type": "transcript", "role": "user", "text": "why"}, {"type": "reply", "say": "because"}]
    s.record_events("x", evs)
    assert evs[0]["utterance"]["role"] == "user" and evs[1]["utterance"]["role"] == "agent"


def test_viewer_gets_history_and_clear():
    store.clear("conv")
    c = TestClient(app)
    c.post("/api/conv/simulate", json={"action": "scramble", "moves": "R U F"})
    with c.websocket_connect("/ws/viewer?session=conv") as ws:
        first = ws.receive_json()
        assert any(u["role"] == "agent" for u in first["conversation"])
    c.delete("/api/conv/conversation")
    assert c.get("/api/conv/conversation").json() == []


def test_describe_session_for_llm():
    c = TestClient(app)
    snap = c.post("/api/desc/simulate", json={"action": "scramble", "moves": "R U R' F2 D L'"}).json()["snapshot"]
    text = describe(snap)
    assert "Current step 1" in text and "Next move:" in text and "'" not in text.split("Next move:")[1].split(".")[0]
    assert "scanning" in describe({"phase": "scanning", "faces_seen": ["W"], "missing": ["Y"]})


def test_agent_messages_merge_runs():
    store.clear("m")
    store.add("m", "agent", "Hold the cube.")
    store.add("m", "agent", "Cross: right up")
    store.add("m", "user", "why that move")
    msgs = Agent().messages("m", None)
    assert [m["role"] for m in msgs] == ["system", "assistant", "user"]
    assert "Cross: right up" in msgs[1]["content"]
