# CubeVision

Look at a Rubik's cube through Meta Ray-Ban glasses and get CFOP coaching in your ear, one step at a time.

```
 Ray-Ban Meta glasses            Android (thin relay)                   Web app (does all the work)
 ┌──────────────┐   DAT SDK    ┌──────────────────────┐   WebSocket   ┌───────────────────────────────────┐
 │ camera 15fps ├────────────►│ JPEG @ ~5 fps ────────┼──────────────►│ vision plug-in (friend's model)    │
 │ mic          ├─ Bluetooth ─►│ PCM16 (optional) ─────┼──────────────►│ speech plug-in (speech-to-speech)  │
 │ speakers     │◄─ Bluetooth ─┤ play audio / TTS ◄────┼───────────────┤ scan → validate → CFOP → track     │
 └──────────────┘              └──────────────────────┘   JSON events └───────────────────────────────────┘
```

## Layout

| Path | What it is |
|---|---|
| `backend/cubevision/cube.py` | Cube model. Move tables come from 3D geometry, not memorised tables. Handles wide, slice and rotation notation. |
| `backend/cubevision/pieces.py` | State validation: colour counts, impossible pieces, twisted corners, flipped edges, parity. Each error lists the stickers involved. |
| `backend/cubevision/assemble.py` | Builds a full cube from per-face observations. Works out each face's rotation and averages sticker colours across frames. |
| `backend/cubevision/solver/` | CFOP: optimal cross, F2L search (picks the easiest pair next), all 57 OLL and 21 PLL, and a 2-look beginner mode. |
| `backend/cubevision/tracker.py` | Live session: scanning → solving → solved, one move at a time. Follows the user's turns from what the camera sees. A wrong turn is walked back with undo moves; a dropped cube goes back to scanning and the solve continues. Pure logic, no I/O. |
| `backend/cubevision/coach.py` | The coach: what to say and when. Speech queue paced by the client's playback acks, barge-in, echo rejection, voice commands, answers from the LLM, recovery prompts, post-solve breakdown. Every line that can come up more than once has several variants (never the same one twice in a row), and a second recovery within a minute gets a short form. |
| `backend/cubevision/phrasing.py` | Beginner wording for every move and step. Never notation, and never a way to hold the cube: each side is named by its centre colour and turned clockwise, counter-clockwise or a half turn as seen looking straight at it ("Turn the side with the blue centre clockwise."). |
| `backend/cubevision/eleven.py`, `llm.py` | ElevenLabs realtime speech-to-text + text-to-speech; OpenAI Responses API (`gpt-6-luna`). |
| `backend/cubevision/plugins.py` | **Plug-in points for the vision model and speech-to-speech.** |
| `backend/cubevision/vision/` | Vision model: dataset conversion, training, inference plug-in, evaluation. |
| `backend/cubevision/server.py` | FastAPI app: device and viewer WebSockets ([PROTOCOL.md](PROTOCOL.md)), per-session settings, REST test API, simulator, legacy dashboard at `/`. |
| `backend/cubevision/agent.py` | Legacy voice agent (fallback stack): a local LLM (llama.cpp, OpenAI-compatible) given the live cube state and the recent conversation. |
| `backend/cubevision/conversation.py` | Conversation log per session (user transcripts and agent lines). Kept in memory and appended to `backend/data/conversations/<session>.jsonl`. |
| `backend/cubevision/remote_speech.py` | Legacy speech plug-in (fallback stack) that connects the backend to the speech service. Streams mic audio for transcription, emits transcripts, and speaks replies. |
| `speech/` | Legacy local speech service (fallback) (Python 3.12): Parakeet-RNNT-1.1B for speech-to-text, Kokoro-82M for text-to-speech, Silero for voice activity detection. |
| `frontend/` | Nuxt web app: agent avatar, hands-free mic, and a live transcript of the conversation. |
| `mobile/` | Expo (React Native) relay app for Android and iPhone. The Meta Wearables Device Access Toolkit 1.0.1 is wrapped in a local Expo module, `mobile/modules/cube-glasses`: Kotlin for Android, Swift for iOS. |

## Run the web app

```bash
cd backend
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                      # ~200 tests, no network
.venv/bin/uvicorn cubevision.server:app --host 0.0.0.0 --port 8000
cd ../frontend && npm install && npm run dev       # the web app, http://localhost:3000
```

The web app and the phone relay talk to the backend with the v2 wire protocol in [PROTOCOL.md](PROTOCOL.md). The simulator (`POST /api/<session>/simulate` with `live_scan`, `scramble`, `next_move`, `wrong_move`, `drop`, `rescan`, `show_all`) runs the whole loop with a virtual cube, so you don't need glasses or a vision model. `demo` (the **Run demo** button in the web app's Settings) does all of it in one go: a fixed virtual cube is scanned and solved from start to finish with the real coach, as a fallback when the glasses or the camera misbehave during a demonstration. The old dashboard at http://localhost:8000 still works for a quick look.

## Voice coach (v2)

The coach listens all the time (ElevenLabs realtime Scribe), speaks with ElevenLabs TTS, and answers questions with OpenAI `gpt-6-luna`. Put the keys in a `.env` file in the repo's parent directory (`../.env` from the repo root; the backend searches upward from `backend/`, and real environment variables win):

```bash
ELEVENLABS_API_KEY=...
OPENAI_API_KEY=...
```

Without keys the server still runs, as a text-only coach (`snapshot.voice.stt/tts/llm` are false).

| Variable | Default | |
|---|---|---|
| `CUBEVISION_VOICE_ID` | `cgSgspJ2msm6clMCkdW9` (Jessica, premade) | coach voice |
| `CUBEVISION_TTS_MODEL` / `CUBEVISION_TTS_FORMAT` | `eleven_flash_v2_5` / `mp3_44100_128` | |
| `CUBEVISION_STT_MODEL` | `scribe_v3_live` (falls back to `scribe_v2_realtime`) | |
| `CUBEVISION_STT_VAD_SECS` | `0.5` | silence that ends an utterance |
| `CUBEVISION_OPENAI_MODEL` / `CUBEVISION_LLM_EFFORT` | `gpt-6-luna` / `none` | |
| `CUBEVISION_VISION` | built-in model if `backend/models` has weights (`models/cpu` without CUDA) | `none` turns vision off |
| `CUBEVISION_NO_DOTENV=1` | | don't read `.env` (the tests set this) |

Per-session settings are changed from the web page (see PROTOCOL.md): **voice output** `web` (default) or `glasses` — which side plays the coach; **mic source** `glasses` (default) or `web` — whose mic is listened to; **level** `full` (default: one step for the top face, one to finish) or `2look` (two shorter steps each); **stt**, **tts**, **llm** `local` (default) or `cloud` — see "Local models" below.

You can interrupt the coach at any time: it stops, listens, and answers using the live session (current step, the moves you just did, what's next). Short commands skip the LLM: "next", "repeat", "go back", "start over". The coach ignores its own voice coming back through the glasses mic.

Live check against real services (server on :8010):

```bash
.venv/bin/uvicorn cubevision.server:app --port 8010 &
.venv/bin/python scripts/voice_smoke.py --url ws://127.0.0.1:8010   # transcript, answer audio, barge-in, latencies
```

From the command line:

```bash
.venv/bin/python scripts/feed.py scramble "R U R' F2 D L'"            # scan a virtual cube
.venv/bin/python scripts/feed.py file scripts/example_observations.json  # pipe in your own squares
.venv/bin/python scripts/feed.py solve                                  # follow the coach to solved
```

## Legacy local voice stack (fallback)

The previous fully-local voice stack still works, for running without cloud keys. With `ELEVENLABS_API_KEY` set, ElevenLabs takes precedence; without it, a `CUBEVISION_SPEECH` plug-in provides the coach's text-to-speech (and its mic handling). Four processes: your llama.cpp server, the speech service, the backend and the web app. The speech service keeps NeMo and torch out of the main backend. Run **one** speech service at a time: each one holds about 6–10 GB of RAM while Parakeet runs on the CPU.

```bash
# 1. Speech service: Parakeet STT + Kokoro TTS + Silero VAD on :8001
cd speech
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
.venv/bin/uvicorn cubespeech.server:app --host 127.0.0.1 --port 8001

# 2. Backend, with the speech plug-in
cd backend
CUBEVISION_SPEECH=cubevision.remote_speech:RemoteSpeech \
    .venv/bin/uvicorn cubevision.server:app --host 0.0.0.0 --port 8000

# 3. Web app
cd frontend && npm install && npm run dev      # http://localhost:3000
```

In the old web app you clicked **Start talking** and spoke. Voice activity detection decides when you've finished an utterance. Your words appear in the transcript, then the agent answers with speech, using the live cube state as context. The mic is paused while the agent is talking so it doesn't transcribe its own voice.

- **LLM.** `CUBEVISION_LLM_URL` defaults to `http://127.0.0.1:8080/v1`; set it to `off` to have the agent repeat what you said. `CUBEVISION_LLM_MODEL` defaults to `unsloth/Qwen3.5-9B-GGUF:Q8_0`; set it to `auto` to use whichever model the server reports as loaded. Qwen's thinking mode is switched off for each request because it adds seconds to every reply; set `CUBEVISION_LLM_THINK=1` to keep it on.
- **Conversation history.** Each session's history lives in the backend, so a page reload or a second viewer sees the same transcript, and it survives restarts. It's stored in `backend/data/conversations/` (or `$CUBEVISION_DATA/conversations/`). Read it with `GET /api/<session>/conversation`, and clear it with `DELETE` on the same path or the **Clear** button.

- **Devices.** Parakeet runs on the CPU by default, leaving the GPU to llama.cpp; it takes about 0.25 s to transcribe a 4 s utterance. `CUBESPEECH_STT_DEVICE=cuda` runs it in fp16 on the GPU (about 2.7 GB of VRAM). `auto` uses the GPU when at least 3.5 GB is free when the service starts, which can leave too little room for an LLM that loads later. Kokoro runs on the CPU (`CUBESPEECH_TTS_DEVICE`) and is about 15× faster than real time.
- **Voice.** Change it with `CUBESPEECH_VOICE`; the default is `af_heart`.
- **Speech service API.** Without the backend, you can call `POST /tts {"text"}` to get a WAV, `POST /stt` with raw PCM16 at 16 kHz to get `{"text"}`, or stream audio to `WS /ws/listen` for VAD-segmented transcripts.
- **Missing words.** Install `espeak-ng` so Kokoro can pronounce words that aren't in its dictionary.

## Vision model contract (for the vision side)

Write a class with a `detect(jpeg: bytes) -> list[dict]` method. It returns one dict for each cube face visible in the frame. Run the server with `CUBEVISION_VISION=yourpkg.module:YourClass`.

```json
[{"grid": [["W","R","G"], ["O","W","W"], ["Y","B","W"]],
  "up": "G",
  "confidence": [[0.9, 0.8, 0.95], [1, 1, 1], [0.7, 1, 1]]}]
```

- `grid` gives the 3×3 colours **as they appear in the image**: row 0 is the top of the image. Use `W Y R O G B`, or `?` / `null` for a sticker you can't read. The centre colour identifies the face.
- The model **does not have to know the face's rotation.** The assembler tries every rotation and keeps the ones where every corner and edge is a real piece. On random scrambles this finds the right cube 99% of the time. Otherwise it reports "ambiguous" and asks to see two faces at once. It never silently picks a wrong cube.
- `up` is optional. It's the centre colour of the neighbouring face that appears above this face in the image, when both are visible. When given, it settles the rotation.
- `confidence` is optional. It weights the vote across frames, so a misread sticker in one frame gets outvoted.
- `probs` is optional and better than `confidence`: for each sticker (image orientation, like `grid`) the probabilities of `W Y R O G B`, scaled by how visible the sticker is, or `null` if it can't be read. The scan averages these per sticker across frames and accepts the most likely *legal* cube only when it clearly beats every other legal cube and stays the same for a few frames (see `assemble.py`). The built-in model sends it.
- `neighbors` is optional and generalises `up`: `{"top": "G", "right": "R", "bottom": null, "left": null}` gives the centre colour of the face across each image edge of the grid. Any one of them settles the rotation.
- `center_inferred` and `quad` (image corners) are optional extras the built-in model emits. The backend ignores them.

### Built-in vision model

`backend/cubevision/vision/` implements this contract. YOLO finds the cube, YOLO-pose finds each face's 4×4 sticker grid, a homography flattens each face, a small CNN classifies each sticker (6 colours or occluded), and colour-scheme rules fix the face identity, the rotation and red/orange mix-ups.

```bash
cd backend
.venv/bin/pip install -r requirements-vision.txt     # plus torch for your platform
# weights: backend/models/{det,pose,colour}.pt (or set CUBEVISION_MODELS=<dir>)
.venv/bin/uvicorn cubevision.server:app --port 8000      # loads it by default when the weights exist
.venv/bin/python scripts/replay_video.py clip.mp4 --out ../reports/replay --video-out   # offline replay
```

The dashboard shows the last processed frame with its detections. Training and evaluation are covered in `backend/VISION_TRAINING.md`.
- A sticker-list form also works: `{"center":"W","stickers":[{"row":0,"col":0,"color":"W","conf":0.9}, …]}`.
- The default colour scheme is Western: white opposite yellow, green opposite blue, red opposite orange. To change it, edit `DEFAULT_SCHEME` in `solver/cfop.py`.

## Speech-to-speech contract (legacy plug-ins)

Run the server with `CUBEVISION_SPEECH=pkg.module:Class`. Every method is optional:

- `async speak(session_id, text) -> bytes | None`: turns each coaching line into audio, which the phone plays on the glasses. Return `None` and the phone uses its built-in TTS instead.
- `async on_audio(session_id, pcm16) -> list[events]`: receives mic audio from the glasses (16 kHz mono). Return events to send back, for example `{"type": "answer", "say": "..."}`.
- `context(session_id, snapshot)`: gets the current cube state, step and move after every update, so the agent can answer questions like "why that move?".

## Device and viewer protocol

See [PROTOCOL.md](PROTOCOL.md) (v2): `/ws/device` for the phone relay (binary `0x01` + JPEG frames, `0x02` + PCM16 mic audio, JSON commands; each event as its own message) and `/ws/viewer` for the web app (`{"events", "snapshot"}`). Spoken lines arrive as `speech` events with MP3 audio for the side selected by `voice_output`; events no longer carry `say`.

## Phone relay app (Expo, Android + iPhone)

The phone does no cube logic. A local Kotlin/Swift Expo module, `mobile/modules/cube-glasses`, handles:
- Talking to the glasses through Meta's SDK.
- JPEG-encoding the camera frames and sending them to the server over one WebSocket (`/ws/device`, protocol v2 in `PROTOCOL.md`).
- Playing the coach's `speech` audio on the glasses when the web page's **voice output** is set to *glasses* (reporting `speech_started`/`speech_ended`, honouring `interrupt` and `stop_audio`).
- Forwarding the glasses mic to the server whenever the web page's **mic source** is *glasses* (the default). The mic stays open while the coach speaks, so you can interrupt it.
- On Android, a foreground service ("CubeVision is relaying" notification) keeps camera and mic going with the screen off.

React Native only draws the screen.

**Install:** copy `dist/CubeVision.apk` to an Android 12+ phone and open it. You'll need to allow installs from unknown sources.

**First run:**
1. In the Meta AI app, open your glasses' settings and turn on **Developer Mode**. The APK uses app ID `0`, which only works in Developer Mode.
2. Start the server on your computer: `uvicorn cubevision.server:app --host 0.0.0.0 --port 8000`. The phone and computer need to be on the same Wi-Fi.
3. In CubeVision, type the computer's LAN IP (e.g. `192.168.1.10`; `host:port` or a full `ws://` URL also work) and tap **Connect**.
4. **Allow permissions** (Bluetooth, microphone, notifications).
5. **Link glasses**: the Meta AI app opens; approve, and it returns to CubeVision.
6. **Start**: the first time, Meta AI asks for camera permission.

**Advanced** (bottom of the screen): mock glasses, video quality (Medium 504x896 / High 720x1280) and frames sent per second (5/10/15, default 15 = every glasses frame; the server always works on the newest frame, so more frames means fresher ones, not a queue). It also shows the live frame rates: glasses → sent, and what the server processes.

**Frame-rate stats:** `GET /api/<session>/stats` (also `snapshot.frames`, and a `frames[...]` line in the backend log every 5 s) gives frames received/processed/dropped per second and p50/p90 ms per stage: phone encode, uplink, wait, vision (det/pose/colour/decode), apply (tracker + coach), and `age` = from the phone getting the frame to its result being applied. Vision is CPU-bound (~0.2 s per frame with a cube in view on an idle i7-1360P); other CPU-heavy jobs on the same machine (training, evaluation, builds) slow it several-fold, so keep the machine quiet while demoing. `CUBEVISION_TORCH_THREADS` (default 6) and `CUBEVISION_FRAME_PIPELINE=legacy` (old drop-while-busy behaviour) are available as switches.

**Mock glasses:** with no glasses connected, the phone's back camera can stand in for the glasses camera, using Meta's Mock Device Kit.

**Rebuild the APK:**
```bash
cd mobile && npm install
npx expo prebuild --platform android
cd android && ANDROID_HOME=<android-sdk> ./gradlew assembleRelease
# -> android/app/build/outputs/apk/release/app-release.apk
```
This needs JDK 17–24 and about 8 GB of free disk; the first build downloads the NDK. The release build is signed with the debug key, which is fine for sideloading. Set up a real keystore before distributing it.

**iPhone (via EAS cloud build):**

You need a free Expo account, logged in with `npx eas-cli@latest login`, and an Apple Developer account ($99/year). The iPhone needs iOS 17.2 or later.

```bash
cd mobile
npx eas-cli@latest device:create                          # register your iPhone (open the link on the phone)
npx eas-cli@latest build -p ios --profile preview         # sign in with your Apple ID when asked
```

When the build finishes, EAS shows a QR code and link. Open it on the iPhone to install the app. Then on the iPhone, turn on Settings → Privacy & Security → **Developer Mode** and restart when asked. Meta's iOS SDK frameworks are downloaded on `npm install` by `modules/cube-glasses/scripts/fetch-ios-sdk.js`, so EAS fetches them automatically.

To use your own Meta app ID for release channels instead of Developer Mode, change the two `meta-data` values in `mobile/modules/cube-glasses/android/src/main/AndroidManifest.xml` (Android) and `ios.infoPlist.MWDAT` in `mobile/app.json` (iOS).

Note: the DAT SDK is in developer preview. Store publishing isn't supported yet; to share the app beyond Developer Mode, use Meta's release channels.

## Scan diagnostics

While a session is scanning, the backend saves every frame it processes together with what vision saw in it and what the scan assembler believed at that moment, one directory per attempt under `backend/data/diagnostics/` (`frames/*.jpg`, `frames.jsonl`, `events.jsonl`, `summary.json`; details in `backend/cubevision/diag.py`). The oldest runs are deleted to stay under 3 GB.

```bash
cd backend
.venv/bin/python scripts/scan_diag.py                                  # list runs
.venv/bin/python scripts/scan_diag.py latest                           # per-second timeline of the newest run
.venv/bin/python scripts/scan_diag.py latest --truth "U R2 F ..."      # + sticker accuracy against a known scramble
.venv/bin/python scripts/scan_diag.py latest --replay                  # the saved frames through the current code
```

Microphone audio that reaches speech-to-text is recorded as well (never while the mic is muted), in `*-mic` runs: `mic.wav` plus a timeline of raw and accepted transcripts and of when each coach line played. `scripts/mic_diag.py` lists them, prints the timeline, and can replay a recording through the local or cloud speech-to-text. `CUBEVISION_DIAG_AUDIO=off` turns only the audio recording off.

`GET /api/diag` lists the newest runs. Frames are also recorded while solving (runs marked `solve`, each frame with the tracker's plan position, pending undo moves and best alternative cubes); `scan_diag.py <run>` prints a per-second timeline for those too. `CUBEVISION_DIAG=off` turns recording off, `scan` records only while scanning; `CUBEVISION_DIAG_DIR` and `CUBEVISION_DIAG_MAX_MB` change where and how much. The backend log is kept in `backend/data/logs/`.

## Local models (speech-to-text, voice, language model)

The three models the coach uses can each run in the cloud (ElevenLabs Scribe, ElevenLabs TTS, OpenAI `gpt-6-luna`) or on our own GPU machine: Parakeet-TDT 0.6B v2, Kokoro-82M and Qwen 3.5 9B (llama.cpp). The web app's settings modal switches each one (`stt`, `tts`, `llm`: `local` | `cloud`, default `local`); when the chosen side is unavailable the other is used and the modal says so.

On the GPU machine (`speech/`):

- `cubespeech.server` (port 8001): Parakeet + Kokoro + Silero VAD. `/tts` returns WAV or MP3, `/ws/listen` streams partial and final transcripts.
- `llama serve -hf unsloth/Qwen3.5-9B-GGUF:Q8_0 ...` (port 8080): OpenAI-compatible, thinking switched off.
- `cubespeech.gateway` (port 8787): the only thing exposed. Every request needs `Authorization: Bearer <key>`; `/speech/...` and `/llm/...` are proxied to the two services.
- A tunnel publishes the gateway. Currently a quick Cloudflare tunnel, whose URL changes on every restart; the newest is in `~/cubevision-models/public_url` on that machine.

All four run as systemd user services (`cubevision-llm`, `cubevision-speech`, `cubevision-gateway`, `cubevision-tunnel`, with lingering enabled so they start at boot); logs are in `~/cubevision-models/logs/`.

The backend needs only the gateway key (`CUBEVISION_LOCAL_KEY` in `.env`). The gateway's address defaults to the current tunnel URL (`DEFAULT_LOCAL_URL` in `backend/cubevision/providers.py`, or `CUBEVISION_LOCAL_URL`) and can be changed while everything is running: Settings -> Models -> "Local models address" in the web app (or `POST /api/local {"url": ...}`). The choice is saved in the data directory and survives restarts. `CUBEVISION_LOCAL_URL_CMD` is optional: a shell command that prints the current URL, re-run when the gateway stops answering (useful where the backend can ssh to the GPU machine).

`backend/scripts/model_bench.py` compares local and cloud latency and accuracy for all three; `backend/scripts/voice_smoke.py --models local|cloud` runs the whole voice loop against a running server.

## Start, Stop and Start over

A session is either idle or running. Idle: the web app shows Start, the glasses are released, nothing is watched, heard or said. Start (web app or phone) makes it running on both; Stop (the web app's header, or "Release glasses" on the phone) goes back to idle and keeps the cube and the plan, so Start resumes; Start over clears them and also ends idle.

The phone app can be built with the server address and access token baked in, so neither has to be typed: `CUBEVISION_AUTH_TOKEN=... CUBEVISION_DEFAULT_SERVER=<host> ./gradlew assembleRelease` in `mobile/android` (values come from the environment at build time and are not in the repo).

## Authentication

Set `CUBEVISION_AUTH_TOKEN` (in `.env`, or the container environment) and every HTTP route and both WebSockets require it; see PROTOCOL.md. The web app asks for the token on its Start screen and remembers it in the browser; the phone app has an "Access token" field under the server address. Only `GET /health` and `GET /api/auth` answer without it. With the variable unset the server is open, which is only acceptable on a trusted network. The models gateway on the GPU machine has its own key (`CUBEVISION_LOCAL_KEY`), and the services behind it listen on localhost only.

## Docker / Coolify

`docker-compose.yml` builds `backend/` (API, WebSockets and vision on CPU; port 8000) and `frontend/` (the web app; port 3000). The vision weights are not in git: put `det.pt`, `pose.pt` and `colour.pt` into the `cubevision-models` volume (`/models`). Required environment: `CUBEVISION_AUTH_TOKEN`, `NUXT_PUBLIC_BACKEND_WS=wss://<backend host>`; for local models `CUBEVISION_LOCAL_KEY`; for the cloud ones `ELEVENLABS_API_KEY`, `OPENAI_API_KEY`.
