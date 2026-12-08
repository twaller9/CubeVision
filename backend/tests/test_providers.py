"""Local / cloud model routing (providers.py, the stt / tts / llm settings)."""
import asyncio
import json

import httpx

from cubevision.providers import LocalLLM, LocalModels, RoutedLLM, RoutedTTS
from cubevision.server import Hub
from test_coach import FakeSTT, FakeTTS, FakeWS


class FakeLocal(LocalModels):
    def __init__(self):
        super().__init__("https://local.test", "k" * 32)
        self.up = {"stt": True, "tts": True, "llm": True}
        self.note = {k: "" for k in self.up}


class NamedTTS(FakeTTS):
    def __init__(self, name, fail=False):
        super().__init__()
        self.name, self.fail, self.asked = name, fail, []

    async def synth(self, text, sid=None):
        self.asked.append(text)
        return None if self.fail else self.name.encode()


class ScriptLLM:
    def __init__(self, name, items=(), fail_at=None):
        self.model, self.items, self.fail_at, self.calls = name, list(items), fail_at, 0

    async def stream(self, instructions, messages, tools=None):
        self.calls += 1
        for n, it in enumerate(self.items):
            if self.fail_at == n:
                raise RuntimeError("boom")
            yield it
        if self.fail_at is not None and self.fail_at >= len(self.items):
            raise RuntimeError("boom")

    async def complete_json(self, *a, **k):
        if self.fail_at is not None:
            raise RuntimeError("boom")
        return {"from": self.model}


def test_setting_picks_the_provider_and_falls_back_when_it_is_down():
    async def main():
        loc = FakeLocal()
        hub = Hub(tts=NamedTTS("cloud"), llm=ScriptLLM("cloud"), stt_key="key", local=loc)
        view = FakeWS()
        hub.viewers["p"] = {view}
        assert hub.get_settings("p")["tts"] == "local"                      # local is the default
        assert [k for k, _ in hub.providers("p", "tts")] == ["local", "cloud"]
        await hub.set_settings("p", {"tts": "cloud", "llm": "bogus"})
        assert [k for k, _ in hub.providers("p", "tts")] == ["cloud", "local"]
        assert hub.get_settings("p")["llm"] == "local"                      # bad value ignored
        loc.mark_down("llm", "unreachable")
        assert [k for k, _ in hub.providers("p", "llm")] == ["cloud"]
        pv = hub.snapshot("p")["voice"]["providers"]
        assert pv["llm"] == {"want": "local", "using": "cloud",
                             "local": {"ok": False, "configured": True, "model": "Qwen 3.5 9B", "note": "unreachable"},
                             "cloud": {"ok": True, "configured": True, "model": "cloud", "note": ""}}
        assert pv["tts"]["want"] == "cloud" and pv["tts"]["using"] == "cloud" and pv["stt"]["using"] == "local"
        assert hub.snapshot("p")["voice"]["llm"] is True
    asyncio.run(main())


def test_without_local_models_nothing_changes():
    async def main():
        hub = Hub(tts=NamedTTS("cloud"), stt_key="key")
        pv = hub.snapshot("n")["voice"]["providers"]
        assert pv["tts"]["using"] == "cloud" and pv["tts"]["local"] == {
            "ok": False, "configured": False, "model": "Kokoro-82M", "note": "not set up"}
        assert pv["llm"]["using"] is None and pv["llm"]["cloud"]["note"] == "no API key"
        assert hub.coach("n").tts is hub.tts          # the coach talks to the cloud voice directly
    asyncio.run(main())


def test_routed_tts_uses_the_other_voice_when_the_first_gives_nothing():
    async def main():
        a, b = NamedTTS("local", fail=True), NamedTTS("cloud")
        tts = RoutedTTS(lambda: [("local", a), ("cloud", b)])
        assert await tts.synth("hello") == b"cloud" and a.asked == ["hello"]
        assert await RoutedTTS(lambda: []).synth("hello") is None
        ok = RoutedTTS(lambda: [("local", NamedTTS("local")), ("cloud", b)])
        assert await ok.synth("hi") == b"local"
    asyncio.run(main())


def test_routed_llm_falls_back_only_before_anything_was_said():
    async def collect(llm):
        return [it async for it in llm.stream("sys", [{"role": "user", "content": "hi"}], None)]

    async def main():
        failed = []
        cloud = ScriptLLM("cloud", [("text", "from cloud")])
        dead = ScriptLLM("local", [], fail_at=0)
        llm = RoutedLLM(lambda: [("local", dead), ("cloud", cloud)], lambda k, w: failed.append(k))
        assert await collect(llm) == [("text", "from cloud")] and failed == ["local"]
        half = ScriptLLM("local", [("text", "half an"), ("text", " answer")], fail_at=1)
        llm = RoutedLLM(lambda: [("local", half), ("cloud", cloud)], lambda k, w: None)
        got = []
        try:
            async for it in llm.stream("sys", [], None):
                got.append(it)
            raise AssertionError("should have raised")
        except RuntimeError:
            pass
        assert got == [("text", "half an")] and cloud.calls == 1          # no second answer on top of half of one
        assert await RoutedLLM(lambda: [("local", dead), ("cloud", cloud)], lambda k, w: None).complete_json(
            "s", "p", {}) == {"from": "cloud"}
    asyncio.run(main())


def test_stt_stream_moves_when_the_setting_or_availability_changes():
    async def main():
        loc = FakeLocal()
        hub = Hub(stt_key="key", local=loc)
        hub.devices["s"] = {FakeWS()}
        made = []

        class Stream(FakeSTT):
            def __init__(self, kind):
                super().__init__()
                self.provider, self.closed = kind, False
                made.append(self)

            async def close(self):
                self.closed = True
        import cubevision.server as srv
        orig_local, orig_cloud = srv.LocalSTT, srv.ElevenSTT
        srv.LocalSTT = lambda local, p, f: Stream("local")
        srv.ElevenSTT = lambda key, p, f: Stream("cloud")
        try:
            await hub.audio("s", b"a", "glasses")
            assert [m.provider for m in made] == ["local"] and made[0].fed == [b"a"]
            await hub.set_settings("s", {"stt": "cloud"})
            await hub.audio("s", b"b", "glasses")
            assert [m.provider for m in made] == ["local", "cloud"] and made[0].closed and made[1].fed == [b"b"]
            await hub.set_settings("s", {"stt": "local"})
            loc.mark_down("stt", "unreachable")
            await hub.audio("s", b"c", "glasses")                     # wanted local, but it is down: stay on cloud
            assert len(made) == 2 and made[1].fed == [b"b", b"c"]
        finally:
            srv.LocalSTT, srv.ElevenSTT = orig_local, orig_cloud
    asyncio.run(main())


def test_local_llm_routes_actions_first_then_streams_a_plain_answer():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        assert request.headers["authorization"] == "Bearer " + "k" * 32
        if "response_format" in body:                                   # the action router
            said = body["messages"][-1]["content"]
            action = "next" if "what do I do now" in said else "none"
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"action": action})}}]})
        chunks = ["<think>hmm</think>", "Blue is ", "opposite green."]
        sse = "".join(f"data: {json.dumps({'choices': [{'delta': {'content': c}}]})}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})

    async def main():
        loc = FakeLocal()
        loc._http = httpx.AsyncClient(transport=httpx.MockTransport(handler),
                                      headers={"Authorization": "Bearer " + "k" * 32})
        llm = LocalLLM(loc)
        tools = [{"type": "function", "name": "next", "description": "next move", "parameters": {}},
                 {"type": "function", "name": "repeat", "description": "say again", "parameters": {}}]
        out = [it async for it in llm.stream("sys", [{"role": "user", "content": "ok what do I do now"}], tools)]
        assert out == [("tool", "next", {})]
        enum = seen[0]["response_format"]["json_schema"]["schema"]["properties"]["action"]["enum"]
        assert enum == ["next", "repeat", "none"] and seen[0]["temperature"] == 0.0
        out = [it async for it in llm.stream("sys", [{"role": "user", "content": "is blue opposite green?"}], tools)]
        assert out == [("text", "Blue is "), ("text", "opposite green.")]          # thinking never spoken
        answer = seen[-1]
        assert "tools" not in answer and answer["messages"][0] == {"role": "system", "content": "sys"}
        assert answer["chat_template_kwargs"] == {"enable_thinking": False}
    asyncio.run(main())


def test_local_models_need_a_key_and_default_to_the_built_in_address(monkeypatch, tmp_path):
    from cubevision.providers import DEFAULT_LOCAL_URL
    for k in ("CUBEVISION_LOCAL_URL", "CUBEVISION_LOCAL_KEY", "CUBEVISION_LOCAL_URL_CMD"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CUBEVISION_DATA", str(tmp_path))
    assert LocalModels.from_env() is None                                   # no key: not set up
    monkeypatch.setenv("CUBEVISION_LOCAL_KEY", "k" * 32)
    loc = LocalModels.from_env()
    assert loc.url == DEFAULT_LOCAL_URL and not loc.ok("tts")               # set up, not checked yet
    monkeypatch.setenv("CUBEVISION_LOCAL_URL", "https://x.test/")
    assert LocalModels.from_env().url == "https://x.test"                   # the variable beats the built-in default


def test_local_address_can_be_changed_while_running_and_is_remembered(monkeypatch, tmp_path):
    monkeypatch.setenv("CUBEVISION_DATA", str(tmp_path))
    monkeypatch.setenv("CUBEVISION_LOCAL_KEY", "k" * 32)
    monkeypatch.delenv("CUBEVISION_LOCAL_URL", raising=False)
    monkeypatch.delenv("CUBEVISION_LOCAL_URL_CMD", raising=False)
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        if "new-tunnel" in str(request.url):
            return httpx.Response(200, json={"speech": {"stt": True, "tts": True}, "llm": {"data": [{"id": "q"}]}})
        return httpx.Response(530)

    async def main():
        loc = LocalModels.from_env()
        loc._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        hub = Hub(tts=NamedTTS("cloud"), local=loc)
        view = FakeWS()
        hub.viewers["u"] = {view}
        await loc.refresh()
        assert hub.snapshot("u")["voice"]["local"]["ok"] is False
        assert await hub.set_local_url("u", "https://new-tunnel.trycloudflare.com/") == []
        v = hub.snapshot("u")["voice"]["local"]
        assert v["url"] == "https://new-tunnel.trycloudflare.com" and v["ok"] and v["configured"]
        assert hub.snapshot("u")["voice"]["providers"]["tts"]["using"] == "local"       # live at once
        assert view.sent, "viewers are told"
        for bad in ("javascript:alert(1)", "https://user:pw@evil.test", "ftp://x.test", "https://x.test/?a=b", "not a url"):
            ev = await hub.set_local_url("u", bad)
            assert ev and ev[0]["type"] == "warning", bad
        assert loc.url == "https://new-tunnel.trycloudflare.com"
        assert LocalModels.from_env().url == "https://new-tunnel.trycloudflare.com"    # survives a restart
        await hub.set_local_url("u", "")                                                # back to the default
        assert loc.url == loc.default_url() and LocalModels.saved_url() == ""
        nokey = Hub()
        assert (await nokey.set_local_url("z", "https://a.test"))[0]["type"] == "warning"
        assert nokey.snapshot("z")["voice"]["local"]["configured"] is False
    asyncio.run(main())
