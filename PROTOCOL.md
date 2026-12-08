# CubeVision wire protocol (v2)

One backend (`backend/cubevision/server.py`, port 8000), two kinds of client:

- **viewer** – the web app: `WS /ws/viewer?session=default`
- **device** – the phone relay for the glasses: `WS /ws/device?session=default`

Everything a client needs is either in the **snapshot** (full current state, safe to re-render
from at any time) or in an **event** (something that just happened, used for animation and audio).

- Viewers receive `{"events": [...], "snapshot": {...}}`; the first message also has
  `"conversation": [...]`.
- Devices receive each event as its own JSON message (no snapshot).

Cube states are 54 characters, faces in `U R F D L B` order, 9 stickers each, row-major
(see `cube.py`); colours `W Y R O G B`, `?` = not seen yet.

## Authentication

When the server has `CUBEVISION_AUTH_TOKEN` set, every HTTP route and both WebSockets need it:
`Authorization: Bearer <token>`, or `?token=<token>` where headers cannot be set (WebSocket URLs
from a browser or the phone, `<img>` URLs). Without it HTTP answers `401 {"error": "unauthorized"}`
and a WebSocket handshake is refused. Open without a token: `GET /health` and `GET /api/auth`, which
returns `{"required": bool, "ok": bool}` (`ok` = the token sent with that request is valid) so a
client can find out whether to ask for one. With no token configured everything is open.

## Settings (per session, changed from the web page or the phone)

```json
{"voice_output": "web", "mic_source": "glasses", "level": "full", "mic": "on", "stt": "local", "tts": "local", "llm": "local"}
```

| key | values | default | meaning |
|---|---|---|---|
| `voice_output` | `web` \| `glasses` | `web` | Which client plays the coach's voice. Only that side gets `audio_b64`. |
| `mic_source` | `glasses` \| `web` | `glasses` | Which client's `0x02` mic audio is fed to speech-to-text. Audio from the other side is dropped. |
| `level` | `2look` \| `full` | `full` | Last-layer method: `full` = one step for the top face and one to finish (full OLL + PLL), `2look` = two shorter steps each. |
| `stt`, `tts`, `llm` | `local` \| `cloud` | `local` | Which model does speech-to-text, the voice and the answers: `local` = our own GPU machine (Parakeet-TDT 0.6B v2, Kokoro-82M, Qwen 3.5 9B behind `speech/cubespeech/gateway.py`), `cloud` = ElevenLabs Scribe, ElevenLabs TTS, OpenAI. When the chosen one is unavailable the other is used; `snapshot.voice.providers` says which. |
| `mic` | `on` \| `off` | `on` | `off` = muted: mic audio from both sides is dropped and speech-to-text is closed, so the coach just talks one-way. Clients stop capturing while it is off. |

## Snapshot

```jsonc
{
  "phase": "scanning",              // scanning | solving | solved
  "display_state": "WW?…",          // what to paint. While scanning: scan frame, '?' unknown.
                                    // While solving/solved: the SOLVING frame (how the user holds it).
  "faces_seen": ["W","G"], "missing": ["Y","R","O","B"],
  "stickers_known": 23,             // 0..54
  "settings": {"voice_output": "web", "mic_source": "glasses", "level": "full", "mic": "on", "stt": "local", "tts": "local", "llm": "local"},
  "started": false,                 // Start was pressed on the phone or the web app (shared)
  "clients": {"device": true, "camera": true, "device_mic": true, "viewers": 1},
                                    // + "link": {"recv_fps", "glasses_fps", "uplink_ms", "slow"} while a phone streams;
                                    //   slow = frames leave the glasses but barely reach the server
                                    // camera = a frame arrived in the last 2 s
  "voice": {"state": "idle",        // idle | hearing | thinking | speaking
            "stt": true, "tts": true, "llm": true,    // some provider works for this
            "providers": {"stt": {"want": "local", "using": "local",   // using: local | cloud | null
                                  "local": {"ok": true, "configured": true, "model": "Parakeet-TDT 0.6B v2", "note": ""},
                                  "cloud": {"ok": true, "configured": true, "model": "ElevenLabs Scribe", "note": ""}},
                          "tts": {…}, "llm": {…}}},   // note: short reason when ok is false ("unreachable", "no API key")
  "caption": "Turn the side with the blue centre clockwise.",   // last coach line (text of last speech)

  // solving / solved only
  "orientation": {"top": "Y", "front": "G", "bottom": "W", "right": "O", "rotation_from_scan": "x2"},
  "steps": [{"index": 0, "phase": "cross", "title": "White cross", "moves": ["F","R'"],
             "status": "current"}],          // done | current | todo ; phase: cross|f2l|oll|pll|auf
  "step_index": 0, "move_index": 3, "total_moves": 52,   // counts over the planned solution
  "next": {"move": "R'", "say": "Now the red side, counter-clockwise.", "kind": "plan"},
                                    // kind: plan | undo. null when nothing to do. `move` is a face
                                    // turn (U D L R F B with optional ' or 2) in the solving frame
                                    // = display frame, so it can be animated directly. `say` names
                                    // the side by its centre colour and the direction as seen
                                    // looking straight at that side; never notation or a way to hold it.
  "breakdown": null                 // solved only, see `solved`
}
```

Legacy keys (`solution`, `state`) stay for old clients and tests.

## Server → client events

Every event has `type`. Events never carry `say` any more; anything spoken arrives as `speech`.

| type | fields | meaning |
|---|---|---|
| `welcome` | | reply to `hello` |
| `settings` | `settings` | settings changed (also sent to a device right after `welcome`) |
| `reset` | `demo`? | session started over. With `demo: true` the full demo (below) starts on a fresh virtual cube: viewers clear the old solve but stay where they are instead of returning to the Start screen. |
| `start` / `stop` | | The session was started / stopped (see `start` / `stop` under client messages). A device that gets `start` begins streaming, one that gets `stop` releases the glasses; a viewer leaves / returns to its Start screen. `start` is also sent to a device right after `welcome` + `settings` when the session is already running. |
| `scan_progress` | `faces_seen`, `missing`, `stickers_known` | scan advanced |
| `scan_error` | `errors`, `ambiguous` | scan inconsistent |
| `solution` | `orientation`, `steps`, `total_moves` | cube fully read, plan ready. The display frame switches from scan frame to solving frame (`orientation.rotation_from_scan` is the whole-cube rotation between them). `orientation` is for drawing only: the coach never asks the user to hold the cube a particular way. |
| `step` | `index`, `of`, `phase`, `title` | a CFOP step begins |
| `move` | `move`, `say`, `kind`, `move_index` | the move to demonstrate now (same as `snapshot.next`) |
| `progress` | `move_index`, `moves_done` | the user did these moves (in order); animate them |
| `off_track` | `detected_moves`, `undo` | the user did wrong move(s) `detected_moves`; animate them. The next `move` events walk through `undo`. |
| `step_done` | `index`, `phase`, `title`, `label`, `stickers` | step finished. `stickers` = indices into `display_state` of what was just solved (highlight them). `label` e.g. "White cross". |
| `lost` | `reason` | tracking lost (dropped cube etc.); back to scanning, stickers cleared |
| `solved` | `breakdown` | done: confetti. |
| `speech` | `id`, `text`, `kind`, `interrupt`, `audio_b64`?, `audio_format` | coach line. `audio_b64` (a complete MP3 file) is present only for the client selected by `voice_output`. `interrupt: true` = stop and drop whatever is playing/queued first; otherwise queue. `kind`: coach \| answer \| celebrate \| nudge. Carries `utterance` (conversation record). |
| `stop_audio` | `reason` | stop playback now and clear the queue (barge-in, reset) |
| `voice` | `state` | idle \| hearing \| thinking \| speaking |
| `transcript` | `role: "user"`, `text`, `final` | live STT. Partials have `final: false`; the final one carries `utterance`. |
| `conversation_cleared` | | |

`breakdown`:

```jsonc
{"total_seconds": 312.4, "total_moves": 58, "mistakes": 2, "rescans": 0, "questions": 3,
 "phases": [{"phase": "cross", "title": "White cross", "seconds": 41.2, "moves": 7}],
 "summary": "…", "tip": "…"}      // short spoken-style text from the LLM (may be "")
```

## Client → server

Binary: `0x01` + JPEG (device camera frame), `0x02` + PCM16 mono 16 kHz (~100 ms chunks, mic).

Frame metadata (optional, relay app 2.1+): the JPEG may start with a comment segment
`FF D8 FF FE <len> "CVM1" + JSON`, e.g. `{"seq", "t", "enc", "clock_synced", "glasses_fps",
"send_fps", "quality", "w", "h"}`; `t` = ms since the epoch on the server's clock when the phone
got the frame from the SDK. Decoders ignore comments, so this is fully backward compatible.
The server processes the newest frame whenever vision is free; older waiting frames are dropped.
Rates and per-stage timings: `GET /api/{session}/stats` and `snapshot.frames`.

Clock sync: `welcome` carries `"caps": ["frame_meta", "clock"]`. A device may then send
`{"type": "clock", "t": <phone ms>}`; the server answers only that socket with
`{"type": "clock", "t": <same>, "server": <server ms>}`.

JSON:

| type | fields | from | meaning |
|---|---|---|---|
| `hello` | `device`, `app_version`, `caps` | device | `caps` ⊇ `["speech","stop_audio","settings"]` for v2 relays |
| `settings` | any of the settings keys | any | change settings |
| `local` | `url` | viewer | set the address of the local models gateway for every session, now, without a restart (`""` = the default). Kept across restarts. The result shows in `snapshot.voice.local` = `{"url", "default", "configured", "ok", "note"}`; a URL that is not a plain http(s) address gets a `warning` event. Also `POST /api/local {"url"}`. |
| `start` / `stop` | | any | The session has two states. **Idle** (not started, the default, and where Stop and Start over end): the web app shows its Start screen, the phone releases the glasses, camera frames and mic audio are dropped and the coach says nothing. **Running** (after `start`): the phone streams, the cube is read, the coach talks. `stop` keeps the cube and the plan, so `start` resumes; `reset` clears them and also ends idle. Both are idempotent and only a change is broadcast. `snapshot.started` says which state it is. |
| `speech_started` / `speech_ended` | `id` | whichever client plays audio | playback boundaries, used for barge-in and pacing |
| `command` | `action`: `next` \| `back` \| `repeat` \| `rescan` \| `reset` | any | same as saying it |
| `say` | `text` | viewer | a typed user utterance (also used by tests) |
| `mic` | `on` | device | the device mic is (not) streaming |
| `reset`, `config`, `observations`, `load_state`, `clear_conversation` | | any | as before |

## Voice loop

- Speech-to-text: ElevenLabs realtime Scribe, always listening, server-side VAD commit.
- Barge-in: a partial transcript while the coach is speaking (and that isn't just the coach's
  own words echoed back) → `stop_audio`, pending speech dropped, the utterance is answered.
- Replies: `gpt-6-luna` (OpenAI Responses API) with the live session as context and tools
  to act (`next`, `back`, `repeat`, `rescan`, `reset`).
- Text-to-speech: ElevenLabs streaming TTS, one MP3 per sentence.

## Backend details (clarifications, all additive)

- `lost.reason`: `"lost"` (tracking failed, e.g. dropped cube) or `"rescan"` (user/LLM asked to
  read the cube again). Either way the next `solution` continues the solve; steps that are already
  done in the new plan are skipped silently.
- `stop_audio.reason`: `"barge_in"` or `"reset"`.
- One audio viewer per session: the newest viewer that connected with `?audio=1` gets `audio_b64`
  and is the only viewer whose `0x02` mic audio and `speech_*` acks are used (with none, any
  viewer). `speech_*` acks only count from the `voice_output` side. A device `hello` closes older
  device sockets of the same session; a device `hello` mid-solve re-speaks the current move.
- Sends are concurrent with a 2 s timeout per socket; a socket that stalls is closed and dropped.
- `back` is shown as a `progress` whose `moves_done` is the *inverse* of the move being taken back
  (so animating `moves_done` from the old display state lands on the new one), then a `move`.
- While `next.kind == "undo"`, `move_index` stays at the plan position; `display_state` is the
  cube as it really is (wrong turns included).
- Extra fields that may appear and can be ignored: `welcome.snapshot`, `solution.solution` (legacy
  full solution), `orientation.say` (never spoken).
- `speech` events are paced by the server: the next one is sent after `speech_ended` for the
  previous `id` (or a timeout from the audio length if no ack arrives), so clients rarely need a
  queue. Every viewer gets `audio_b64` when `voice_output` is `web`.
- REST helpers: `POST /api/{session}/say {"text"}`, `POST /api/{session}/command {"action"}`,
  `POST /api/{session}/settings {…settings}`, `GET /api/{session}` (snapshot).
  `POST /api/{session}/simulate {"action"}` with `live_scan` | `scramble` | `next_move` (does the
  shown move, undo moves included) | `wrong_move` | `show_all` | `drop` (3 random turns → the
  tracker goes `lost`, or `off_track` if it can still explain them) | `rescan` (re-reads the
  current simulated cube live, without a new scramble) | `demo` (the full demo: starts the
  session, then scans and solves a fixed virtual cube from start to finish on its own, each move
  once the coach has stopped talking; camera frames are ignored and `snapshot.demo` is true until
  "Start over" / `stop` / another simulator scan. `moves` = another scramble).
