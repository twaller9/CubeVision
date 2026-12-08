// Coach voice playback + browser mic capture.
//
// Playback (only when settings.voice_output === 'web'): `speech` events with `audio_b64` (MP3)
// are queued; `interrupt` drops whatever is playing/queued first; `stop_audio` stops now.
// Every item that starts playing gets speech_started, and speech_ended when it finishes or
// is cut off.
//
// Mic (only when settings.mic_source === 'web'): AudioWorklet -> 16 kHz PCM16, ~100 ms
// chunks, sent as binary 0x02 frames. Always on — barge-in is handled server-side, so the
// mic is never paused while the coach speaks (echoCancellation keeps it clean).

import type { ServerEvent } from '~/utils/protocol'

type SpeechEv = Extract<ServerEvent, { type: 'speech' }>
const AUDIO_FRAME = 0x02
const UNLOCK_KEY = 'cv-unlocked'

let ctx: AudioContext | null = null
let queue: SpeechEv[] = []
let current: { src: AudioBufferSourceNode, id: SpeechEv['id'] } | null = null
let busy = false // decoding the next item
let generation = 0 // bumps on stop; stale decodes are dropped
let micStream: MediaStream | null = null
let micNode: AudioWorkletNode | null = null
let micSource: MediaStreamAudioSourceNode | null = null
let workletLoaded = false
let micStarting: Promise<void> | null = null
let wired = false

export function useVoice() {
  const unlocked = useState('audio-unlocked', () => false) // the Start gate was passed
  const audioRunning = useState('audio-running', () => false)
  const micLive = useState('mic-live', () => false)
  const micError = useState<string | null>('mic-error', () => null)
  const playing = useState('audio-playing', () => false)
  const { snapshot, send, sendBinary, onBatch } = useSession()

  const voiceOutput = computed(() => snapshot.value?.settings?.voice_output ?? 'web')
  const micSourceSetting = computed(() => snapshot.value?.settings?.mic_source ?? 'glasses')
  const muted = computed(() => snapshot.value?.settings?.mic === 'off')
  /** this page should be capturing its mic: it is the mic source and the mic isn't muted */
  const webMicWanted = computed(() => micSourceSetting.value === 'web' && !muted.value)

  function ensureCtx() {
    if (!ctx) {
      ctx = new AudioContext()
      ctx.onstatechange = () => { audioRunning.value = ctx?.state === 'running' }
      audioRunning.value = ctx.state === 'running'
    }
    return ctx
  }

  /** Must run inside a user gesture. */
  async function unlock() {
    const ac = ensureCtx()
    try { await ac.resume() } catch { /* retried on next gesture */ }
    audioRunning.value = ac.state === 'running'
    unlocked.value = true
    try { sessionStorage.setItem(UNLOCK_KEY, '1') } catch { /* private mode */ }
    if (webMicWanted.value) await startMic()
  }

  function rememberedUnlock() {
    try { return sessionStorage.getItem(UNLOCK_KEY) === '1' } catch { return false }
  }

  // ------------------------------------------------------------ playback
  function stopAll() {
    generation++
    queue = []
    busy = false
    if (current) {
      const { src, id } = current
      current = null
      src.onended = null
      try { src.stop() } catch { /* already stopped */ }
      send({ type: 'speech_ended', id })
    }
    playing.value = false
  }

  function enqueue(ev: SpeechEv) {
    if (!ev.audio_b64 || voiceOutput.value !== 'web') return
    if (ev.interrupt) stopAll()
    queue.push(ev)
    pump()
  }

  async function pump() {
    if (current || busy) return
    const item = queue.shift()
    if (!item) { playing.value = false; return }
    const ac = ctx
    if (!ac || ac.state !== 'running') { queue = []; playing.value = false; return } // locked: text still shows
    busy = true
    const gen = generation
    try {
      const bytes = Uint8Array.from(atob(item.audio_b64!), c => c.charCodeAt(0))
      const buf = await ac.decodeAudioData(bytes.buffer)
      if (gen !== generation) return
      const src = ac.createBufferSource()
      src.buffer = buf
      src.connect(ac.destination)
      src.onended = () => {
        if (current?.src !== src) return
        current = null
        send({ type: 'speech_ended', id: item.id })
        pump()
      }
      current = { src, id: item.id }
      busy = false
      playing.value = true
      send({ type: 'speech_started', id: item.id })
      src.start()
    } catch (e) {
      console.warn('[cubevision] playback failed', e)
      // (no `finally` resetting busy: the pump() below may already be decoding the next clip)
      if (gen === generation) { busy = false; pump() }
    }
  }

  // ------------------------------------------------------------ mic
  function startMic() {
    // one start at a time: concurrent calls (gate + settings watcher) would open two streams
    if (micStream) return Promise.resolve()
    if (!micStarting) micStarting = doStartMic().finally(() => { micStarting = null })
    return micStarting
  }

  async function doStartMic() {
    micError.value = null
    try {
      const ac = ensureCtx()
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('Microphone needs https or localhost')
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      })
      if (!webMicWanted.value) { stream.getTracks().forEach(t => t.stop()); return }
      micStream = stream
      if (!workletLoaded) {
        await ac.audioWorklet.addModule('/pcm-capture.worklet.js')
        workletLoaded = true
      }
      if (micStream !== stream) return // stopped (setting changed) while loading the worklet
      micNode = new AudioWorkletNode(ac, 'pcm-capture')
      micNode.port.onmessage = (e: MessageEvent<ArrayBuffer>) => {
        const pcm = new Uint8Array(e.data)
        const frame = new Uint8Array(pcm.length + 1)
        frame[0] = AUDIO_FRAME
        frame.set(pcm, 1)
        sendBinary(frame.buffer)
      }
      micSource = ac.createMediaStreamSource(micStream)
      micSource.connect(micNode)
      micLive.value = true
      micStream.getAudioTracks()[0]?.addEventListener('ended', stopMic)
    } catch (e) {
      micError.value = e instanceof Error ? e.message : String(e)
      stopMic()
    }
  }

  function stopMic() {
    micSource?.disconnect(); micSource = null
    micNode?.disconnect(); micNode = null
    micStream?.getTracks().forEach(t => t.stop()); micStream = null
    micLive.value = false
  }

  function wire() {
    if (wired) return
    wired = true
    onBatch(({ events }) => {
      for (const ev of events) {
        if (ev.type === 'speech') enqueue(ev)
        else if (ev.type === 'stop_audio' || ev.type === 'reset') stopAll()
      }
    })
    watch(webMicWanted, (want) => {
      if (want && unlocked.value) startMic()
      else if (!want) stopMic()
    })
    watch(voiceOutput, (o) => { if (o !== 'web') stopAll() })
    // A remembered unlock skips the gate, but the AudioContext still needs a gesture.
    // Until then pump() drops speech (captions still show) and the mic worklet is silent; the
    // page says so (soundPaused / mic status) instead of claiming "Mic live" (FE-B1).
    const resume = () => {
      if (ctx && ctx.state !== 'running') {
        ctx.resume().then(() => { audioRunning.value = ctx?.state === 'running' }).catch(() => {})
      }
    }
    for (const t of ['pointerdown', 'pointerup', 'keydown', 'touchend'])
      window.addEventListener(t, resume, { capture: true })
  }

  return { unlocked, audioRunning, micLive, micError, playing, voiceOutput, micSourceSetting, muted, webMicWanted, unlock, rememberedUnlock, wire, ensureCtx, startMic, stopMic }
}
