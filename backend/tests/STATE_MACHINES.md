# CubeVision: implicit state machines and the bugs they cause

This is a pre-demo audit, done 2026-12-07 against the working tree. No source files were changed.

**What was added**
- `tests/test_sm_coach.py` and `tests/test_sm_hub.py`: 17 repro tests, all `xfail(strict=True)`.
- Run them with `cd backend && .venv/bin/python -m pytest -q tests/test_sm_*.py`.
- Today that gives `17 xfailed`. Once a bug is fixed its test XPASSes, which fails the strict run. Remove the marker at that point.
- `--runxfail` shows each failure.

**How to read the labels**
- *Reproduced*: a failing test, or a live run against a private server on :8012 (no keys, `CUBEVISION_VISION=none`).
- *Certain*: the exact code path is unambiguous, but there is no test.
- *Suspected*: depends on timing, network or device behaviour.
- The frontend and mobile parts were traced from code; nothing was run on a device or in a browser. I re-checked mobile #1 and frontend B1/B10 myself.

---

## Part 1 — State machines

### M1. Session phase (tracker.py `Session`)

`phase` is the explicit field. In practice the state is `phase` plus `resuming`, `solve_reason`, `solution is None`, and whether `undo` is empty.

**States**
- **S0** — scanning, fresh
- **S0r** — scanning, resuming (after `lost` or a rescan)
- **S1** — solving, on plan
- **S1u** — solving, undo pending
- **S2** — solved

**Transitions**

| from | event | to | where |
|---|---|---|---|
| any | `reset()` | S0. `__init__` again; Stats are new. | tracker.py:142 |
| S0, S0r | scan assembles ok → `load_state` → `_start_solution(state, "resume" if resuming else "")` | S1 | :295, :146, :305 |
| S0, S0r, S1 | `_start_solution` fails (`not sol.ok`) | scanning. **Keeps the old `solution`, `states` and `pos`** (SM-10). | :307-310 |
| S1, S1u | `rescan(reason)` / `_relocalise` finds no explanation | S0r. Step time is added to Stats; `rescans` += 1. | :263-278, :503-504 |
| S2 | `rescan()` | S0. `resuming = False`, but **Stats are kept** (SM-11). | :273 |
| S0, S0r | `rescan()` | Same state. The scan buffer is cleared and a `lost` event is emitted anyway. | :265-267 |
| S1 | `_relocalise` explains 1–2 wrong turns | S1u. If the undo list would be longer than 3: replan → S1 (reason `replan`). | :518-529 |
| S1u | the undo moves are seen, or the user says "next" | S1 | :401-408 |
| S1 | the last step is done | S2. Breakdown is computed. | :371-374 |
| S2 | `_relocalise` with `k > 0` plan moves and then a wrong turn | S1u, breakdown cleared. Only reachable through a relocalise. Frames are ignored in S2 (:157). | :514-517 |
| S1, S1u | `replan("level")` | S1 (pos = 0, from `actual_state()`) | :280-284 |
| S0, S2 | `replan` | no-op. The new level applies to the next solve. | :282 |

**Notes**
- In S2 the tracker is frozen (`on_frame` returns `[]`). Leaving S2 takes "start over" or "rescan".
- "scan it again" does **not** match the rescan intent (SM-20).

### M2. Scan buffer lifecycle (`ScanBuffer` via tracker)

This path is owned by another agent; it is listed only for its transitions.

| event | effect | where |
|---|---|---|
| `on_frame` while scanning | `scan.add` per face → `assemble` | :287-303 |
| incomplete | `scan_progress` | :297-299 |
| inconsistent, not ambiguous, and every face has ≥ 8 votes | **silent `scan.reset()`** plus `scan_error`. The display goes back to `?`; the coach's "something doesn't add up" line is rate-limited to once per 10 s (coach.py:245). | :300-303 |
| `rescan`, `reset`, failed solve | buffer cleared | :266, :277, :308 |

**Notes**
- The buffer is **not** cleared when a solution starts. `snapshot.faces_seen` still reports the old scan while solving; this is harmless.
- `Coach.stickers_seen` and `stickers_changed_t` mirror the buffer. They are reset on `reset` and `lost`, and resynced in `tick` (coach.py:719-721).

### M3. Move tracking (`pos`, `undo`, `misses`, `recent`)

**Matching a frame**
- The expected path is the undo moves followed by the next 12 plan moves (`_future`, :389-394).
- A frame that matches path index 0 means "nothing changed": `misses` = 0.
- A frame that matches index j > 0 means `_advance(j)`.

**Unexplained frames**
- Otherwise `recent` += observations (capped at 24) and `misses` += 1 (:461-462).
- At 6 misses, `_relocalise` runs. It returns:
  - `[]` if there are several candidates (keeps waiting until `misses` reaches 18);
  - `rescan("lost")` if there are 0 candidates, or still several after 18 misses;
  - otherwise `off_track` plus an undo or a replan.

**Commands**
- `cmd_next` = `_advance(1)`, which also consumes undo moves.
- `cmd_back` moves back one step within the current step only, and is refused while an undo is pending (:249-258). It **does not touch `history` or `stats`**: the move log still says the move was done.

**Edge**
- In `_relocalise` with `k > 0` (plan moves done before the wrong turn), `_transitions(with_move=False)` can emit `step_done` ("Nice, the cross is done!") *before* `off_track` ("Oops…") in the same batch (:508-513). The user hears a celebration and then a correction.

### M4. Speech queue (coach.py `enqueue` / `_run_queue` / `_play` / `ack`)

**States per line**
1. queued (`self.queue`)
2. **synthesising** — popped by the worker while it awaits `tts.synth`. This state is *not recorded anywhere*.
3. playing, unacked: `deadline = send + est + 1.0` (:401)
4. playing, started: `deadline = started + est + 1.5` (:428)
5. done (`spoken` deque, used for echo)

**Global state:** `gen` (barge-in generation), `playing`, `queue`, `busy = playing or queue` (:371-373).

| event | queued | synthesising | playing |
|---|---|---|---|
| `enqueue(interrupt)` | cleared | **untouched (SM-3)** | `done = True` |
| `enqueue(group=instruction)` | older instructions dropped | **untouched (SM-3)** | cut, and the new line gets `interrupt = True`, only if it is an instruction |
| `stop()` (barge-in or reset) | cleared, `gen` += 1 | dropped (`gen` check, :388) **only if `stop` was called**; `on_partial` and `user_said` call it only when `busy`, which excludes this state (SM-2) | `done = True`. `stop_audio` only if `playing` was set (:439). After the deadline, nothing is sent (SM-8). |
| `ack(speech_started, id)` | – | – | re-base deadline, if `p.id != id` is false. **A string id never matches (SM-1).** |
| `ack(speech_ended, id)` | – | – | done (same id check) |
| deadline | – | – | done |

**Pacing**
- Pacing never gets stuck: every playing state has a finite deadline.
- The worst case is about est + 1.5 s per line when acks are missing: no client, a locked autoplay context, `voice_output` pointing at a client that isn't there, or the string ids.

### M5. Turn-taking / voice state (`voice_state`, `hearing_since`, `thinking`, `answer_task`, `tasks`)

The derived voice state is `hearing` > `speaking` > `thinking` > `idle` (:442-453).

| event | effect | missing |
|---|---|---|
| partial (not noise or echo, ≥ 2 words or 1 long word) | `hearing_since` = now; `stop("barge_in")` if busy | does **not** cancel `answer_task` (SM-4) or a line in synthesis (SM-2) |
| final | `hearing_since` = None → `user_said` | – |
| `user_said` with a quick intent | `stop` if busy → `command()` | does **not** cancel `answer_task`. The stale answer is spoken and **its tool calls run as well** (SM-5). |
| `user_said` with a question | cancel the previous `answer_task`, spawn `_answer` | – |
| `_answer` | `thinking` = True → stream sentences → enqueue → run tools → "When you're ready: …" reminder | the reminder is enqueued even after a barge-in |
| `command(reset)` / `command(rescan)` / tracker `lost` | stop, interrupt line | `answer_task` and the `_summarize` task live on (SM-6, SM-7) |
| `tick` | `hearing` times out after 4 s | – |

### M6. Coach timers (`tick`, every 0.5 s from `Hub.ticker`)

**Scanning**
- Condition: camera seen in the last 3 s, coach quiet, and no new stickers for 8 s, at most once every 20 s.
- Effect: a scan help line.

**Solving**
1. `move_key = (pos, undo, id(solution))` is tracked first.
2. If vision is on and there have been no frames or no cube for 8 s: the "can't see the cube" or "lost the camera picture" nag, at most once every 20 s. **This nag continues forever if the phone stops streaming mid-solve.**
3. Otherwise: the same move for 12 s → one "Take your time" resay per key.

**Edge:** `id(solution)` can be reused by CPython after a rescan. If the new key equals the old one, `move_key_t` is not refreshed and an immediate "Take your time" follows "We'll pick up where we left off". This is rare.

### M7. STT connection (`ElevenSTT`)

**States:** none → connecting (audio buffered, ≤ 3 s) → open (keepalive of 300 ms of silence every 5 s) → dropped (backoff 1 → 30 s) → closed after 60 s idle, or blocked for 60 s on 401, 403 or quota.

**Events:** `feed()` from `Hub.audio`, but only from the `mic_source` side (server.py:167).

**Gaps**
- There is one STT instance per session, and it is shared by *every* web viewer when `mic_source = web`. Two tabs' mic streams are interleaved into one STT stream. This is certain.
- If audio stops mid-utterance (device link drops, `mic_source` switched, glasses mic stops), Scribe has no trailing silence to commit on. The keepalive feeds 0.3 s of silence every 5 s, so with a 0.5 s VAD the final arrives about 10 s later. It is then answered out of context, long after "hearing" timed out. **Suspected; needs the real service.**
- `on_partial` and `on_final` are awaited inside the receive loop. A slow `emit` (see SM-12) also stalls transcription.

### M8. TTS (`ElevenTTS`)

**States per text:** cached, inflight (prefetch), or fetched on demand.

- A failure returns `None`. The line is then sent without audio, and the server waits for its estimated duration in silence, with only the caption shown. There is no retry.
- `prefetch` keeps synthesis latency low for the next instruction. Only un-prefetched lines (answers, nudges, celebrations) spend noticeable time in the hidden *synthesising* state of M4.

### M9. Per-session settings (`Hub.settings`)

| change | effect | gaps |
|---|---|---|
| `voice_output` web ↔ glasses | Only applies to the next `speech`. The line in flight stays on the old side. Web: `stopAll` sends `speech_ended`, so the line ends early, which is fine. Phone: no flush on the switch to web (mobile #4). | – |
| `mic_source` | Gates `Hub.audio` immediately. | A half-finished utterance on the old side is never committed (M7). |
| `level` | `replan("level")` only while solving. | – |

Settings are in memory and survive device and viewer reconnects, but **not a backend restart**. After a restart, `voice_output` falls back to `web`, which matters if the demo uses `glasses`.

### M10. Device and viewer socket lifecycle (server.py)

**Device**
- Connect: added to `devices[sid]` and `emit([])`.
- The device sends `hello` and gets `welcome` + `settings`; an intro is spoken if the scan hasn't started (:283-290).
- Disconnect (`finally`): discarded and **`mic_on = False` unconditionally** (SM-9).
- A reconnect with a new socket coexists with the old half-open one until a send to the old one raises.

**Viewer**
- Connect: added, then the initial snapshot and conversation are sent **outside the lock**. A concurrent `emit` can arrive first; this is benign.
- Disconnect: discarded.

**`emit`**
- Under the per-session lock it awaits every send in sequence, devices first, **with no timeout** (SM-12).
- `audio_b64` goes to *all* viewers when `voice_output = web`, and the first `speech_ended` from any of them ends the line (frontend B2).

**Gaps**
- There is no repeat of the in-flight instruction when a device or viewer reconnects mid-solve. The line that was playing is lost, and the user waits up to 12 s for the idle resay.
- `_reset_vision()` (colour calibration) only runs for the explicit `reset` message or REST reset (:298, :309). It does not run for "start over" by voice, the LLM `reset` tool, rescan or lost, or the simulator scramble (SM-19).

### M11. Frontend (summary; traced from code)

**WS (`useSession.ts`)**
- connecting → open → closed → retry with backoff ×1.6 up to 5 s.
- Stale `onclose` events are guarded. No heartbeat. `send` drops silently when not OPEN.

**Audio unlock (`index.vue:116-129`, `useVoice.ts`)**
- locked → unlocked by a gesture → running.
- A remembered unlock skips the gate after a reload, which leaves the AudioContext suspended (B1).

**Playback (`useVoice.ts:63-117`)**
- States: queue → busy (decoding) → current (playing) → `speech_ended`.
- `stop_audio`, `reset` and `voice_output != web` all call `stopAll` (acks `current`).
- While locked, the queue is dropped without acks.
- A decode error sends no ack.
- In the decode-failure path, `finally` resets `busy` while a new decode is in flight (B10).

**Web mic**
- off → starting → live.
- The guard is checked before the await, so concurrent starts are possible (B9).
- Capture keeps running while disconnected.

**Other machines**
- Solved card: cleared by `reset` or a phase ≠ solved. Confetti fires on the event only, so it does not re-fire on reconnect.
- PhaseRail is driven only by `snapshot.steps`, which is empty while scanning (B4).
- CameraPip polls `/api/vision/debug.jpg`, whose last frame never expires (B3).
- LiveCube keeps `motion` as `reorienting` across a reset (B6).
- The mock driver is exclusive with the real WS.

### M12. Mobile relay (summary; traced from code; another agent is editing mobile/)

**Setup (App.tsx)**
- permissions → SDK ready → linked → streaming.
- `resync` on resume refreshes only the registration state.

**Camera session (`GlassesController`)**
- STARTING → STARTED → stream STARTING → STREAMING → STOPPED or CLOSED → cleanup.
- `Module.streaming` follows *every* stream emission, including the STOPPED that is replayed on subscribe.
- `Module.active` is only cleared by an explicit release.

**Foreground service (`RelayService`)**
- `running` flips asynchronously in `onStartCommand` and `onDestroy`.
- `start()` and `stop()` return early on that flag (mobile #2).

**ServerLink**
- open → connected (sends hello) → dropped → retry after 2 s.
- Binary is dropped while disconnected; text is sent on whatever socket is current.

**Playback (`AudioBridge`)**
- queue → prepared → started → ended.
- Every exit acks, but **the id is sent back as a string** (SM-1).
- No flush on reconnect or on a `voice_output` switch.

**Mic routing**
- off → SCO comm mode → recording.
- The record thread dying is not retried.

---

## Part 2 — Prioritised bugs

Severity is for the live demo described in the brief: glasses coaching, the monitor behind the presenter, a volunteer scramble, a scan, and a solve by voice.

### SM-1 — Phone playback acks never match. Likely-visible (blocker-ish with `voice_output = glasses`). **Reproduced** (test + live).

- `AudioBridge.kt:120` does `event.optString("id")`, so it sends back `"5"`. `coach.py:424` does `p.id != speech_id` with an int.
- Every `speech_started` and `speech_ended` from the phone is ignored, and pacing falls back to `send + est + 1 s`.

**Live run on :8012** (`voice_output = glasses`, a websocket device client acking each speech immediately):
- With int ids, consecutive `speech` events arrive 0.0 s apart.
- With string ids, they arrive 0.0 s, 9.92 s and 2.88 s apart: the full estimated duration of each line.

**Consequences**
- About 1 s of extra dead air after every line.
- If Bluetooth start latency is over 1 s, the server thinks the line has ended while the glasses are still playing it. The echo window then closes early, and a barge-in sends no `stop_audio` (SM-8), so the glasses talk over the user.

**Tests:** `test_sm_coach.py::test_ack_with_string_id_from_phone[speech_ended|speech_started]`

**Fix** (`coach.py:424`):
```python
if p is None or str(p.id) != str(speech_id):
    return
```
Optional, on the phone: `val id = event.opt("id")` and `put("id", id)`.

### SM-12 — `Hub.emit` blocks every client behind one stalled socket. Blocker if it happens. **Reproduced at unit level**; the network trigger is suspected.

- `server.py:143-156` awaits `ws.send_json` for each socket inside the per-session lock, with no timeout.

**How it happens**
- A phone that drops off Wi-Fi without a FIN stays in `devices[sid]`. Its first new socket connects alongside it.
- With `voice_output = glasses`, each `speech` carries about 50–100 KB of MP3. After one or two of those, the websockets write buffer passes its high-water mark, and `send` waits on `drain()` until the ping timeout (about 20–40 s).

**What freezes meanwhile**
- Every viewer.
- The coach's `_play`, which awaits `send`.
- Frame processing: `handle_frame` → `coach.frame` → `handle` → `send`, and `hub.busy` stays True, so new frames are dropped.
- STT callbacks.

**Test:** `test_sm_hub.py::test_stalled_device_socket_blocks_viewers_and_coach`

**Fix:** bound each send and drop the socket on failure.
```python
async def _send_all(ws, msgs, group):
    try:
        for m in msgs:
            await asyncio.wait_for(ws.send_json(m), 2.0)
    except Exception:
        group.discard(ws)
        with contextlib.suppress(Exception):
            await ws.close()
```
In `emit`, under the lock:
```python
await asyncio.gather(*[_send_all(ws, dev_events, self.devices[sid]) for ws in list(self.devices.get(sid, ()))],
                     *[_send_all(ws, [msg], self.viewers[sid]) for ws in list(self.viewers.get(sid, ()))])
```
Also on `hello`, close any other sockets in `devices[sid]`: the newest device wins.

### SM-4, SM-5, SM-6 — The LLM answer in flight is never cancelled on barge-in, quick commands, reset or rescan. Likely-visible. **Reproduced.**

- `coach.py:472-484` (barge-in) and `:504-508` (intent path) return before the cancel at `:509-510`.
- `command()` (`:514-533`) and the `lost` and `reset` handling never touch `answer_task`.

**Effects**
- **SM-4:** after the user interrupts, the remaining streamed sentences and the "When you're ready" reminder are spoken over them.
- **SM-5:** "next" said while the LLM is thinking advances once. Then the stale answer's `next` tool advances again, skipping a move the user never did (pos goes from 1 to 2).
- **SM-6:** after "start over" or a rescan, the old answer about the old cube is spoken.

**Tests** (`test_sm_coach.py`):
- `test_barge_in_does_not_cancel_streaming_answer`
- `test_quick_command_during_answer_double_advances`
- `test_answer_in_flight_survives_reset[reset|rescan]`

**Fix:**
```python
def _cancel_answer(self):
    t, self.answer_task = self.answer_task, None
    if t and not t.done():
        t.cancel()
        self.thinking = False
```
Call it in four places:
1. In `on_partial`, right where `stop("barge_in")` is called. Call it unconditionally when not echo, since the user is talking over the answer.
2. At the top of `user_said`, before the intent check, replacing `:509-510`.
3. In `command()` for `reset` and `rescan`.
4. In `_lines_for` when it sees `lost` or `reset`.

### SM-2, SM-3 — The hidden "synthesising" state is invisible to barge-in and supersede. Likely-visible for un-prefetched lines (answers, nudges, celebrations); edge for instructions. **Reproduced.**

- `_run_queue` pops a line and awaits TTS (`coach.py:380-389`). During that await, `busy` is False, so a barge-in calls no `stop` (`:481`, `:500`). The line then plays over the user (SM-2).
- A newer instruction, or an interrupt line such as `lost` or `off_track`, cannot cut a line still in synthesis. The stale instruction is read out in full before the new one (SM-3).

**Tests** (`test_sm_coach.py`):
- `test_barge_in_during_tts_synthesis_still_plays_the_line`
- `test_stale_instruction_in_synthesis_is_not_superseded[instruction|interrupt]`

**Fix:**
1. Add `cancelled: bool = False` to `Line`.
2. In `_run_queue`, set `self.pending = line` before synth and `self.pending = None` after it; then `if gen != self.gen or line.cancelled: continue`.
3. `busy` becomes `self.playing is not None or bool(self.queue) or self.pending is not None`.
4. In `enqueue`: if `line.interrupt` and `self.pending`, set `self.pending.cancelled = True`. If `line.group == "instruction"` and `self.pending` and `self.pending.group == "instruction"`, set `self.pending.cancelled = True`.

### SM-8 — Barge-in after the server's pacing deadline sends no `stop_audio`. Likely-visible on glasses while SM-1 is open; edge after. **Reproduced.**

- `coach.py:437-440` sends `stop_audio` only if `playing` was set. The server can believe a line is finished while a client is still playing it: missing acks, a late start, or a client-side queue backlog.

**Test:** `test_sm_coach.py::test_barge_in_after_deadline_sends_no_stop_audio`

**Fix:** clients handle `stop_audio` idempotently, so send it whenever anything was sent recently:
```python
recent = bool(self.spoken) and self.clock.now() - self.spoken[-1][1] < ECHO_WINDOW_S + 5
if was or recent or reason != "barge_in":
    await self.send([{"type": "stop_audio", "reason": reason}])
```

### FE-B1 — A reload of the monitor page leaves the coach silent and the web mic dead while showing "Mic live". Likely-visible. **Certain** (checked `index.vue:123-129`).

- A remembered unlock skips the gate. `ensureCtx()` then runs outside a user gesture, so the AudioContext is suspended.
- `pump()` drops every speech (`useVoice.ts:89`).
- With `mic_source = web`, the AudioWorklet in a suspended context produces nothing, while the UI shows "Mic live".

**Recipe:** set `mic_source = web` → Start → F5 → don't click → talk. No transcript appears, the mic icon is green, and the coach's audio is gone.

**Fix:** always show the gate (remove the `rememberedUnlock` branch), or compute `micOn = micLive && ctx.state === 'running'` and show the "click anywhere" hint.

**Demo workaround:** click the page once after any reload.

### FE-B2 / SM-13 — Every viewer tab plays and acks the coach, and every viewer's mic is fed to STT. Likely-visible if a second tab or laptop has the page open. **Certain.**

- `server.py:139-156` sends `audio_b64` to all viewers. Any viewer's `speech_ended` ends the line (`coach.py:421-431`).
- `server.py:162-174` accepts web-side audio from every viewer, interleaving the PCM into one STT stream.

**Recipe:** open two tabs, click Start in both, then `POST /api/default/simulate {"action":"live_scan"}`. The voice is doubled. With `mic_source = web`, transcripts are garbage.

**Fix:**
- In `ws_viewer`, read `ws.query_params.get("audio") == "1"` and keep a per-session `audio_viewer` (the newest one).
- Strip `audio_b64` for the other viewers.
- In `_client_loop`, drop `0x02` audio from non-audio viewers.
- Accept `speech_*` acks only from the `voice_output` side.

**Demo workaround:** exactly one viewer tab.

### MOB-2 — The foreground service can be stopped while streaming. Blocker when it hits (screen off in a pocket). **Suspected.**

- `RelayService.start()` and `stop()` gate on the asynchronously updated `running` flag (`RS:48-63`).
- The STOPPED replayed on subscribe triggers `stop()`, and the following STARTING hits `if (running) return`.
- This is masked whenever the mic is running (`mic_source = glasses` with permission).

**Fix:** drop the `running` guards (`startForegroundService` and `stopService` are idempotent), and drive `streaming` from the session lifecycle rather than every stream emission.

**Pre-demo check:** after tapping Start, confirm the "CubeVision is relaying" notification is present.

### FE-B3 — Camera PiP shows a frozen last frame after the glasses disconnect. Likely-visible if the PiP is on. **Certain.**

- `vision/plugin.py:86-93` never expires `self.last`.

**Fix:** in `server.py:455`, return 204 when `time.monotonic() - max(hub.last_frame.values(), default=-1e9) > 2`. Or, in CameraPip, show "No camera frame" when `!snapshot.clients.camera`.

### FE-B4 — Phase rail empties on drop or rescan. Likely-visible during a drop. **Certain.**

- After `lost`, the snapshot has no `steps`, so PhaseRail shows all `todo`.

**Fix:** keep the last non-empty `steps` and `move_index` in PhaseRail while `phase === 'scanning'`.

### SM-7 — The post-solve summary is spoken after "start over". Edge (needs LLM latency). **Reproduced.**

- `_summarize` (`coach.py:669-692`) is not cancelled. After an LLM delay it enqueues the old solve's summary into the new scan.

**Test:** `test_sm_coach.py::test_summary_spoken_after_reset`

**Fix:**
1. Keep the task: `self.summary_task = self._spawn(self._summarize())`.
2. Cancel it in `command("reset")`, `command("rescan")` and on `reset`/`lost` events.
3. In `_summarize`, after the await, `if s.phase != "solved" or s.stats.breakdown is not bd: return`.

### SM-20 — "scan it again" is not a quick intent. Edge, but it costs an LLM round trip, and without an LLM key the coach says "I can't answer questions". **Reproduced.**

- `coach.py:78`: `scan (?:it|the cube )?again` lacks a space after `it`.

**Test:** `test_sm_hub.py::test_scan_it_again_is_a_quick_intent`

**Fix:** `r"scan (?:it |the cube )?again"`.

### SM-19 — Vision colour calibration is not reset on voice or LLM "start over", rescan, lost, or the simulator scramble. Edge. **Reproduced.**

- `server.py:298` and `:309` are the only calls.

**Test:** `test_sm_hub.py::test_voice_start_over_does_not_reset_vision`

**Fix:** give `Coach` an `on_reset` callback (the Hub passes `_reset_vision`) and call it in `command("reset")`. Decide separately whether rescan should recalibrate.

### SM-9 — A device reconnect overlap marks the mic as off. Edge, cosmetic (mic icon). **Reproduced.**

- `server.py:367` sets `mic_on[sid] = False` in the old socket's `finally`, even though the newer socket reported mic on.

**Test:** `test_sm_hub.py::test_device_reconnect_old_socket_clears_mic_state`

**Fix:** `if not hub.devices.get(session): hub.mic_on[session] = False`, or track `mic_on` per socket.

### SM-11 — A rescan after a solve keeps the old Stats. Edge (encore runs). **Reproduced.**

- `tracker.py:263-278`: in S2, `rescan` keeps `stats.started`, `moves` and `phases`, so the second breakdown includes the first solve.

**Test:** `test_sm_hub.py::test_rescan_after_solved_carries_old_stats`

**Fix:** at the top of `rescan`, add `if self.phase == "solved": self.stats, self.history = Stats(), []`, then continue as before. The `rescans += 1` that follows makes it count 1; skip that increment in this case, so the test expects `rescans == 0`.

### SM-10 — A failed solve leaves the old solution in place with `phase = scanning`. Edge (REST `load_state` only today). **Reproduced.**

- `tracker.py:307-310`.

**Test:** `test_sm_hub.py::test_failed_solve_leaves_stale_solution`

**Fix:** in that branch, `self.solution, self.states, self.step_ends, self.pos, self.undo = None, [], [], 0, []`.

### Remaining frontend and mobile edges (certain from code unless noted; detail in M11/M12)

**Frontend**
- **B5:** the scan→solve reorientation is usually a crossfade, not a rotation (cosmetic).
- **B6:** a reconnect during the 1.5 s reorient leaves `motion = 'reorienting'` until the next solution. Fix: in `createLiveCube.reset()`, add `motion = 'solving'; root.quaternion.identity()`.
- **B7:** a reset during the wrong-move halo freezes the red ring. Fix: `reset()` sets `halo.visible = false`.
- **B8:** `micError` is never shown, and http on a LAN IP has no `mediaDevices`. Load the page via localhost.
- **B9:** concurrent `startMic` creates duplicate streams. Fix: a `starting` promise, and re-check the setting after the await.
- **B10:** after a decode failure, the `finally` in `pump()` resets `busy` mid-decode, so clips overlap and one is never acked. Fix: delete the `finally` (checked).
- **B11:** a context suspended mid-clip blocks the queue (suspected).
- **B12:** clicks while disconnected vanish silently.
- **B13:** no heartbeat.
- **B15:** auto-solve interval POSTs overlap (suspected).

**Mobile**
- **#3:** a glasses-side stop leaves `active` and the mic/SCO held.
- **#4:** no flush on reconnect or on a `voice_output` switch to web, so stale clips play.
- **#5:** audio attributes are fixed at prepare time (suspected).
- **#6:** a hung `prepareAsync` stalls the queue (suspected). Fix: a 3 s watchdog.
- **#7:** overlapping reconnect chains. Fix: `removeCallbacksAndMessages(null)` in `open()`.
- **#8:** `connected` stays true across a Reconnect.
- **#9:** a dead mic thread is not retried.
- **#10:** foreground service types are fixed at first start.
- **#11:** "Linked" sticks after mock is turned off.
- **#12:** `start()` has no try/catch.

### Remaining backend suspicions (no test)

- **STT tail after audio stops** (M7): the final arrives about 10 s later and is answered out of context. Fix: on a `mic_source` change, device disconnect, or `mic on:false`, send a `commit: true` chunk, or close the STT stream.
- **No re-say after a device or viewer reconnect mid-solve:** the in-flight line is lost, and the idle resay comes after 12 s. Fix: on device `hello` while solving, `await c.handle(sess.cmd_repeat())`.
- **"Lost the camera picture" nag every 20 s forever** when the phone stops streaming mid-solve (`coach.py:745-752`). Fix: skip it when `not hub.devices.get(sid)`, or nag only twice.
- **`step_done` celebration before "Oops"** in the same relocalise batch (M3). Fix: when `wrong` is non-empty, filter the `step_done` lines, or defer them until the undo is done.
- **`cmd_back` doesn't update the move log**, so the LLM may say "you just did X" for a move the user took back.
- **`id(solution)` reuse in `move_key`** (M6). Fix: use a monotonically increasing `plan_no` counter in the Session instead of `id()`.
- **A backend restart resets `voice_output` to `web`** (M9). Re-select `glasses` after any restart.

## Demo checklist (no code changes)

1. Use one viewer tab only, opened via `localhost`, and click it once after any reload.
2. If `voice_output = glasses`: apply the one-line SM-1 fix. Without it, expect about 1 s of dead air per line, and the glasses can't be interrupted reliably.
3. After tapping Start on the phone, check that the "CubeVision is relaying" notification is there.
4. Keep the camera PiP off, or expect a frozen frame if the glasses drop.
5. After a backend restart, re-check the settings (`voice_output`, `mic_source`, `level`).
