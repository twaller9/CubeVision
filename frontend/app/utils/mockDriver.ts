// Dev-only scripted backend for ?mock=1. It emits the exact viewer messages of PROTOCOL.md
// ({events, snapshot}) through the same code path as the WebSocket, so every state of the
// page can be exercised without glasses, vision or the real server:
// scanning -> solution -> moves -> a wrong move + undo -> step_done -> lost -> rescan -> solved.
// ?mock=1&auto=0 disables the scripted user; drive it with Space/arrows or the Demo buttons.
// window.__cvMock exposes the driver for scripted screenshots.

import { applyMoves, invertAlg, invertMove, layerStickers, parseMove } from './cubeModel'
import type { Breakdown, ClientMessage, LocalModels, ModelKind, ModelSide, NextMove, ProviderSide, Providers, ServerEvent, Settings, SimAction, Snapshot, Step, StepPhase, Utterance, ViewerMessage, VoiceState } from './protocol'

// Solving frame colour scheme: yellow top, green front, orange right (white cross on the bottom).
const SOLVED = 'Y'.repeat(9) + 'O'.repeat(9) + 'G'.repeat(9) + 'W'.repeat(9) + 'R'.repeat(9) + 'B'.repeat(9)
const SCRAMBLE = "R U2 F' L D2 B R' U F2 D' L2 B' U R2 F D' L' B2 U' R".split(' ')

const PLAN: { phase: StepPhase, title: string, label: string, n: number, stickers: number[] }[] = [
  { phase: 'cross', title: 'White cross', label: 'White cross', n: 4, stickers: [28, 30, 31, 32, 34, 25, 16, 43, 52] },
  { phase: 'f2l', title: 'First pair', label: 'Pair one', n: 3, stickers: [29, 26, 15, 23, 12] },
  { phase: 'f2l', title: 'Second pair', label: 'Pair two', n: 3, stickers: [27, 24, 44, 21, 41] },
  { phase: 'f2l', title: 'Third pair', label: 'Pair three', n: 3, stickers: [33, 42, 53, 39, 50] },
  { phase: 'f2l', title: 'Fourth pair', label: 'First two layers', n: 2, stickers: [35, 51, 17, 48, 14] },
  { phase: 'oll', title: 'Yellow cross', label: 'Yellow cross', n: 2, stickers: [1, 3, 4, 5, 7] },
  { phase: 'oll', title: 'Yellow face', label: 'Yellow face', n: 1, stickers: [0, 1, 2, 3, 4, 5, 6, 7, 8] },
  { phase: 'pll', title: 'Last layer', label: 'Last layer', n: 1, stickers: layerStickers('U') },
  { phase: 'auf', title: 'Final turn', label: 'Solved', n: 1, stickers: [] },
]

// Centre colour of each face in the solving frame. The coach never says how to hold the cube:
// it names a side by its centre colour and turns it as seen looking straight at that side.
const CENTRE: Record<string, string> = { U: 'yellow', R: 'orange', F: 'green', D: 'white', L: 'red', B: 'blue' }
function describe(move: string) {
  const m = parseMove(move)!
  const side = `the side with the ${CENTRE[m.base]} centre`
  if (m.turns === 2) return `Turn ${side} a half turn, either way.`
  return `Turn ${side} ${m.turns === 1 ? 'clockwise' : 'counter-clockwise'}.`
}

type Emit = (m: ViewerMessage) => void

/** A short soft beep as a base64 WAV (stands in for the coach's MP3 with ?mock=1&audio=1). */
function beepWav(ms: number) {
  const rate = 16000, n = Math.round(rate * ms / 1000)
  const buf = new DataView(new ArrayBuffer(44 + n * 2))
  const str = (o: number, t: string) => [...t].forEach((c, i) => buf.setUint8(o + i, c.charCodeAt(0)))
  str(0, 'RIFF'); buf.setUint32(4, 36 + n * 2, true); str(8, 'WAVEfmt ')
  buf.setUint32(16, 16, true); buf.setUint16(20, 1, true); buf.setUint16(22, 1, true)
  buf.setUint32(24, rate, true); buf.setUint32(28, rate * 2, true); buf.setUint16(32, 2, true); buf.setUint16(34, 16, true)
  str(36, 'data'); buf.setUint32(40, n * 2, true)
  for (let i = 0; i < n; i++) {
    const env = Math.min(1, i / 400, (n - i) / 400)
    buf.setInt16(44 + i * 2, Math.sin(i / rate * 2 * Math.PI * 440) * 2500 * env, true)
  }
  let bin = ''
  new Uint8Array(buf.buffer).forEach((b) => { bin += String.fromCharCode(b) })
  return btoa(bin)
}

export function createMockDriver(emit: Emit) {
  const params = new URLSearchParams(location.search)
  let auto = params.get('auto') !== '0'
  const settings: Settings = { voice_output: 'web', mic_source: 'glasses', level: 'full', mic: 'on', stt: 'local', tts: 'local', llm: 'local' }
  // What each provider can do. Local TTS is down, so with the default "local" the TTS row shows
  // a fallback to cloud. Change with window.__cvMock.setProvider('llm', 'cloud', { configured: false, ok: false, model: '' }).
  const providerSides: Record<ModelKind, Record<ModelSide, ProviderSide>> = {
    stt: { local: { ok: true, model: 'Parakeet-TDT 0.6B v2', note: '' }, cloud: { ok: true, model: 'ElevenLabs Scribe', note: '' } },
    tts: { local: { ok: false, model: 'Kokoro-82M', note: 'unreachable' }, cloud: { ok: true, model: 'ElevenLabs Flash v2.5', note: '' } },
    llm: { local: { ok: true, model: 'Qwen 3.5 9B', note: '' }, cloud: { ok: true, model: 'gpt-6-luna', note: '' } },
  }
  // The local models' address ({"type":"local"}): any address containing "down" is unreachable,
  // one containing "bad" is refused with a `warning`,
  // which takes every local side down with it. window.__cvMock.setLocal({ configured: false }).
  const LOCAL_DEFAULT = 'https://cube-models-demo.trycloudflare.com'
  const local: LocalModels = { url: LOCAL_DEFAULT, default: LOCAL_DEFAULT, configured: true, ok: true, note: '' }
  let localTimer: ReturnType<typeof setTimeout> | undefined
  function sides(k: ModelKind): Record<ModelSide, ProviderSide> {
    const s = providerSides[k]
    const reach = local.configured && local.ok
    return {
      local: reach ? { ...s.local } : { ...s.local, ok: false, note: local.configured ? local.note || 'unreachable' : 'no key', configured: local.configured },
      cloud: { ...s.cloud },
    }
  }
  function providers(): Providers {
    const out: Providers = {}
    for (const k of ['stt', 'tts', 'llm'] as const) {
      const want = settings[k]
      const other: ModelSide = want === 'local' ? 'cloud' : 'local'
      const s = sides(k)
      out[k] = { want, using: s[want].ok ? want : s[other].ok ? other : null, local: s.local, cloud: s.cloud }
    }
    return out
  }
  function setLocalUrl(raw: string) {
    const url = raw.trim().replace(/\/+$/, '') || local.default
    let good = false
    try { const u = new URL(url); good = (u.protocol === 'http:' || u.protocol === 'https:') && !!u.hostname } catch { /* bad */ }
    if (url.includes('bad')) good = false // to exercise the server's `warning` answer
    if (!good || !local.configured) {
      send([{ type: 'warning', message: local.configured ? `Not a usable address: ${raw}` : 'No key configured for the local models' }])
      return
    }
    clearTimeout(localTimer)
    // the real server switches at once and answers after re-checking the gateway
    localTimer = setTimeout(() => {
      local.url = url
      local.ok = !url.includes('down')
      local.note = local.ok ? '' : 'unreachable'
      send([])
    }, 1400)
  }
  let started = false
  let demo = false // the full demo ("Run demo" in Settings): a clean run, no slip, no drop
  let phase: Snapshot['phase'] = 'scanning'
  let solving = SOLVED // solving frame
  let scanRotation = 'x2' // scan frame -> solving frame
  let scanState = '?'.repeat(54)
  let truth = SOLVED // the scan-frame truth being revealed
  let revealOrder: number[] = []
  let steps: Step[] = []
  let planMoves: string[] = []
  let moveIndex = 0
  let undo: string[] = []
  let caption = ''
  let voice: VoiceState = 'idle'
  let breakdown: Breakdown | null = null
  let didWrong = false, didDrop = false, rescans = 0, mistakes = 0, questions = 0
  let startedAt = 0
  const stepTimes: number[] = []
  let speechId = 0, uttId = 0
  const conversation: Utterance[] = []
  let timer: ReturnType<typeof setTimeout> | undefined
  let voiceTimer: ReturnType<typeof setTimeout> | undefined
  let paused = false
  const withAudio = params.get('audio') === '1'
  const received: string[] = [] // client messages, for checks

  const known = () => [...scanState].filter(c => c !== '?').length
  const stepStart = (i: number) => steps.slice(0, i).reduce((a, s) => a + s.moves.length, 0)
  const currentStep = () => steps.findIndex(s => s.status === 'current')

  function next(): NextMove | null {
    if (phase !== 'solving') return null
    if (undo.length) return { move: undo[0]!, say: `Let's undo that. ${describe(undo[0]!)}`, kind: 'undo' }
    const m = planMoves[moveIndex]
    return m ? { move: m, say: describe(m), kind: 'plan' } : null
  }

  function snapshot(): Snapshot {
    const scanning = phase === 'scanning'
    const facesSeen = scanning ? [...'URFDLB'].map((_, f) => scanState.slice(f * 9, f * 9 + 9)).filter(f => !f.includes('?')).map(f => f[4]!) : ['W', 'Y', 'R', 'O', 'G', 'B']
    return {
      phase,
      display_state: scanning ? scanState : solving,
      faces_seen: facesSeen,
      missing: ['W', 'Y', 'R', 'O', 'G', 'B'].filter(c => !facesSeen.includes(c)),
      stickers_known: scanning ? known() : 54,
      settings: { ...settings },
      clients: { device: true, camera: true, device_mic: settings.mic === 'on', viewers: 1 },
      started,
      demo,
      voice: { state: voice, ...Object.fromEntries((['stt', 'tts', 'llm'] as const).map(k => [k, sides(k).local.ok || sides(k).cloud.ok])), providers: providers(), local: { ...local } },
      caption,
      orientation: scanning ? null : { top: 'Y', front: 'G', bottom: 'W', right: 'O', rotation_from_scan: scanRotation },
      steps: scanning ? [] : steps.map(s => ({ ...s })),
      step_index: Math.max(0, currentStep()),
      move_index: moveIndex,
      total_moves: planMoves.length,
      next: next(),
      breakdown,
    }
  }

  function send(events: ServerEvent[]) { emit({ events, snapshot: snapshot() }) }

  function setVoice(s: VoiceState) { voice = s; send([{ type: 'voice', state: s }]) }

  function speak(text: string, kind = 'coach', interrupt = true) {
    caption = text
    const utterance: Utterance = { id: ++uttId, role: 'agent', text, ts: Date.now() / 1000, kind }
    conversation.push(utterance)
    voice = 'speaking'
    const ev: Extract<ServerEvent, { type: 'speech' }> = { type: 'speech', id: `m${++speechId}`, text, kind, interrupt, audio_format: 'mp3', utterance }
    if (withAudio && settings.voice_output === 'web') { ev.audio_b64 = beepWav(Math.min(2500, 300 + text.length * 20)); ev.audio_format = 'wav' }
    clearTimeout(voiceTimer)
    voiceTimer = setTimeout(() => setVoice('idle'), 900 + text.length * 45)
    return ev
  }

  // ------------------------------------------------------------------ script
  function startScan(fresh: boolean) {
    phase = 'scanning'
    breakdown = null
    scanState = '?'.repeat(54)
    if (fresh) {
      solving = applyMoves(SOLVED, SCRAMBLE)
      planMoves = invertAlg(SCRAMBLE)
      let at = 0
      steps = PLAN.map((p, index) => {
        const moves = planMoves.slice(at, at + p.n); at += p.n
        return { index, phase: p.phase, title: p.title, moves, status: index === 0 ? 'current' : 'todo' }
      })
      moveIndex = 0; undo = []; didWrong = false; didDrop = false; rescans = 0; mistakes = 0; questions = 0
      stepTimes.length = 0
      scanRotation = 'x2'
    } else {
      scanRotation = "y"
    }
    truth = applyMoves(solving, scanRotation.includes('x2') ? 'x2' : "y'")
    // reveal face by face, a few stickers at a time, like a person turning the cube
    revealOrder = []
    for (const f of [2, 0, 1, 5, 4, 3]) {
      const idx = [4, 0, 1, 2, 3, 5, 6, 7, 8].map(i => f * 9 + i)
      revealOrder.push(...idx.sort((a, b) => ((a * 7) % 5) - ((b * 7) % 5)))
    }
  }

  function scanTick() {
    const chunk = revealOrder.splice(0, 4 + (revealOrder.length % 3))
    const s = [...scanState]
    for (const i of chunk) s[i] = truth[i]!
    scanState = s.join('')
    const evs: ServerEvent[] = [{ type: 'scan_progress', faces_seen: snapshot().faces_seen!, missing: snapshot().missing!, stickers_known: known() }]
    if (known() === 4) evs.push(speak('Hold the cube up and slowly turn it so I can see every side.'))
    if (!revealOrder.length) return solve()
    send(evs)
  }

  function solve() {
    phase = 'solving'
    if (!startedAt) startedAt = performance.now()
    stepTimes[currentStep()] ??= performance.now()
    const cs = steps[currentStep()]!
    const n = next()!
    send([
      { type: 'solution', orientation: snapshot().orientation!, steps: steps.map(s => ({ ...s })), total_moves: planMoves.length },
      { type: 'step', index: cs.index, of: steps.length, phase: cs.phase, title: cs.title },
      { type: 'move', move: n.move, say: n.say, kind: n.kind, move_index: moveIndex },
      speak(rescans ? `Got it again. ${n.say}` : `Got it! I'll name each side by its centre colour, so hold it however you like. ${cs.title} first. ${n.say}`),
    ])
  }

  function userMove(correct = true) {
    if (phase !== 'solving') return
    const n = next()
    if (!n) return
    if (!correct) {
      const wrong = n.move.startsWith('U') ? 'R' : 'U'
      solving = applyMoves(solving, wrong)
      undo = [invertMove(wrong)]
      mistakes++
      const u = next()!
      return send([
        { type: 'off_track', detected_moves: [wrong], undo: [...undo] },
        { type: 'move', move: u.move, say: u.say, kind: 'undo', move_index: moveIndex },
        speak(`Oops, that wasn't quite the move I meant. ${u.say}`, 'nudge'),
      ])
    }
    solving = applyMoves(solving, n.move)
    const evs: ServerEvent[] = []
    if (n.kind === 'undo') {
      undo.shift()
      evs.push({ type: 'progress', move_index: moveIndex, moves_done: [n.move] })
    } else {
      moveIndex++
      evs.push({ type: 'progress', move_index: moveIndex, moves_done: [n.move] })
    }
    const si = currentStep()
    if (n.kind === 'plan' && moveIndex === stepStart(si) + steps[si]!.moves.length) {
      const st = steps[si]!
      st.status = 'done'
      stepTimes[si] = (performance.now() - (stepTimes[si] ?? performance.now())) / 1000
      evs.push({ type: 'step_done', index: si, phase: st.phase, title: st.title, label: PLAN[si]!.label, stickers: PLAN[si]!.stickers })
      if (si + 1 < steps.length) {
        const ns = steps[si + 1]!
        ns.status = 'current'
        stepTimes[si + 1] = performance.now()
        const nm = next()!
        evs.push({ type: 'step', index: ns.index, of: steps.length, phase: ns.phase, title: ns.title })
        evs.push({ type: 'move', move: nm.move, say: nm.say, kind: nm.kind, move_index: moveIndex })
        evs.push(speak(`Nice, ${PLAN[si]!.label.toLowerCase()} done. Now the ${ns.title.toLowerCase()}. ${nm.say}`, 'celebrate'))
      } else {
        phase = 'solved'
        breakdown = makeBreakdown()
        evs.push({ type: 'solved', breakdown })
        evs.push(speak('Solved! That was brilliant. Have a look at how it went.', 'celebrate'))
      }
    } else {
      const nm = next()
      if (nm) {
        evs.push({ type: 'move', move: nm.move, say: nm.say, kind: nm.kind, move_index: moveIndex })
        evs.push(speak(nm.say, 'coach'))
      }
    }
    send(evs)
  }

  function makeBreakdown(): Breakdown {
    const by = new Map<string, { phase: string, title: string, seconds: number, moves: number }>()
    const names: Record<string, string> = { cross: 'Cross', f2l: 'First two layers', oll: 'Top face', pll: 'Last layer', auf: 'Final turn' }
    steps.forEach((s, i) => {
      const key = s.phase === 'auf' ? 'pll' : s.phase
      const e = by.get(key) ?? { phase: key, title: names[key]!, seconds: 0, moves: 0 }
      e.seconds += Math.max(4, (stepTimes[i] ?? 0)) + s.moves.length * 6.5
      e.moves += s.moves.length
      by.set(key, e)
    })
    const phases = [...by.values()].map(p => ({ ...p, seconds: Math.round(p.seconds * 10) / 10 }))
    return {
      total_seconds: phases.reduce((a, p) => a + p.seconds, 0),
      total_moves: planMoves.length + mistakes * 2,
      mistakes, rescans, questions,
      phases,
      summary: 'You kept a steady pace through the cross and the pairs, and recovered quickly from the one slip.',
      tip: 'Find the pair before you start turning. Spotting it first saves most of the F2L time.',
    }
  }

  function drop() {
    if (phase !== 'solving') return
    rescans++
    phase = 'scanning'
    scanState = '?'.repeat(54)
    send([{ type: 'lost', reason: 'dropped' }, speak('I lost track of the cube. Show me all the sides again, no rush.', 'nudge')])
    startScan(false)
  }

  function reset() {
    demo = false
    startedAt = 0
    caption = ''
    send([{ type: 'stop_audio', reason: 'reset' }, { type: 'reset' }])
    startScan(true)
    send([])
  }

  async function answer(text: string) {
    questions++
    const words = text.split(' ')
    setVoice('hearing')
    for (let i = 1; i <= words.length; i++) {
      await wait(110)
      send([{ type: 'transcript', role: 'user', text: words.slice(0, i).join(' '), final: false }])
    }
    const utterance: Utterance = { id: ++uttId, role: 'user', text, ts: Date.now() / 1000 }
    conversation.push(utterance)
    send([{ type: 'transcript', role: 'user', text, final: true, utterance }])
    setVoice('thinking')
    await wait(900)
    const n = next()
    send([speak(n ? `Good question. This move only turns one layer, the rest stays still. ${n.say}` : 'Good question! Keep going, you are doing great.', 'answer')])
  }
  const wait = (ms: number) => new Promise(r => setTimeout(r, ms))

  // ------------------------------------------------------------------ autoplay
  function schedule(ms: number) {
    clearTimeout(timer)
    if (!auto || paused) return
    timer = setTimeout(autoTick, ms)
  }
  function autoTick() {
    if (phase === 'scanning') { scanTick(); return schedule(phase === 'scanning' ? 380 : 3600) }
    if (phase === 'solved') return
    const si = currentStep()
    const inStep = moveIndex - stepStart(si)
    if (si === 1 && inStep === 1 && !didWrong && !undo.length) { didWrong = true; userMove(false); return schedule(3200) }
    if (si === 3 && inStep === 0 && !didDrop) { didDrop = true; drop(); return schedule(1800) }
    const wasStep = si
    userMove(true)
    schedule(currentStep() !== wasStep ? 3600 : 2600)
  }

  // ------------------------------------------------------------------ transport
  const driver = {
    hello(): ViewerMessage {
      startScan(true)
      schedule(1200)
      return { events: [{ type: 'welcome' }], snapshot: snapshot(), conversation: [...conversation] }
    },
    send(data: string | ArrayBuffer) {
      if (typeof data !== 'string') return // mic audio: ignored
      const msg = JSON.parse(data) as ClientMessage
      received.push(data)
      switch (msg.type) {
        case 'settings': {
          const { type: _t, ...rest } = msg
          Object.assign(settings, rest)
          send([{ type: 'settings', settings: { ...settings } }])
          break
        }
        case 'start':
        case 'stop':
          started = msg.type === 'start'
          send([{ type: msg.type }])
          break
        case 'command':
          if (msg.action === 'next') userMove(true)
          else if (msg.action === 'repeat' || msg.action === 'back') { const n = next(); send([speak(n?.say ?? caption)]) }
          else if (msg.action === 'rescan') drop()
          else reset()
          break
        case 'reset': reset(); schedule(1000); break
        case 'say': answer(msg.text); break
        case 'local': setLocalUrl(msg.url); break
        default: break // speech_started / speech_ended
      }
    },
    simulate(action: SimAction) {
      if (action === 'demo') {
        startedAt = 0; caption = ''
        send([{ type: 'stop_audio', reason: 'reset' }, { type: 'reset', demo: true }])
        startScan(true)
        demo = started = auto = true
        didWrong = didDrop = true // nothing goes wrong in the demo
        send([{ type: 'start' }])
        return schedule(600)
      }
      if (action === 'live_scan') { reset(); schedule(600) }
      else if (action === 'next_move') userMove(true)
      else if (action === 'wrong_move') userMove(false)
      else if (action === 'drop') drop()
      else if (action === 'rescan') { drop(); schedule(600) }
      if (phase === 'scanning' && !auto) { while (phase === 'scanning') scanTick() }
    },
    close() { clearTimeout(timer); clearTimeout(voiceTimer); clearTimeout(localTimer) },
    // for scripted screenshots
    pause() { paused = true; clearTimeout(timer) },
    resume() { paused = false; schedule(100) },
    setAuto(on: boolean) { auto = on; if (on) schedule(300); else clearTimeout(timer) },
    finishScan() { while (phase === 'scanning') scanTick() },
    scanSome(n: number) { for (let i = 0; i < n && phase === 'scanning'; i++) scanTick() },
    move: userMove,
    drop,
    reset,
    answer,
    state: () => ({ phase, moveIndex, step: currentStep(), next: next() }),
    received: () => [...received],
    stopAudio: () => send([{ type: 'stop_audio', reason: 'barge_in' }]),
    setProvider(kind: ModelKind, side: ModelSide, patch: Partial<ProviderSide>) {
      Object.assign(providerSides[kind][side], patch)
      send([])
    },
    setLocal(patch: Partial<LocalModels>) {
      Object.assign(local, patch)
      send([])
    },
  }
  ;(window as unknown as { __cvMock: typeof driver }).__cvMock = driver
  return driver
}
