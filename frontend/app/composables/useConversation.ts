// Voice conversation with the agent through the CubeVision backend (/ws/viewer).
//
// - Mic: 16 kHz PCM16 is streamed up as binary 0x02 frames; the speech service's
//   VAD finds utterances, Parakeet transcribes them.
// - Speech: events carrying `audio_b64` (Kokoro WAV) are played in order, and
//   `useAgent().speaking` is true only while they play.
// - Transcript: the server logs every user transcript and agent line (backend
//   conversation.py). Viewers get the history on connect, then each new event
//   carries its `utterance` record; ids de-duplicate across reconnects.
//
// Half-duplex: the mic is paused while the agent speaks so it doesn't hear itself.

export interface Utterance {
  id: number
  role: 'user' | 'agent'
  text: string
  ts: number // unix seconds
  kind?: string
}

type ListenState = 'off' | 'idle' | 'speech' | 'processing'

const AUDIO = 0x02
const TAIL_MS = 300 // keep the mic paused briefly after playback ends
// Events that start something new and cut off any speech still queued (mirrors the phone).
const INTERRUPTING = new Set(['welcome', 'reset', 'solution', 'progress', 'off_track', 'lost'])

let ws: WebSocket | null = null
let reconnectTimer: ReturnType<typeof setTimeout> | undefined
let ctx: AudioContext | null = null
let micStream: MediaStream | null = null
let micNode: AudioWorkletNode | null = null
let playQueue: { audio: string, text: string }[] = []
let current: AudioBufferSourceNode | null = null
let resumeTimer: ReturnType<typeof setTimeout> | undefined
let workletLoaded = false
let micPaused = false

export function useConversation() {
  const connected = useState('conv-connected', () => false)
  const micOn = useState('conv-mic', () => false)
  const listen = useState<ListenState>('conv-listen', () => 'off')
  const transcript = useState<Utterance[]>('conv-transcript', () => [])
  const error = useState<string | null>('conv-error', () => null)
  const { speaking, text: agentText } = useAgent()
  const { snapshot: cubeSnapshot } = useCube()
  const config = useRuntimeConfig()

  function backendUrl() {
    const configured = config.public.backendWs as string
    const base = configured || `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.hostname}:8000`
    const session = (config.public.session as string) || 'default'
    return `${base.replace(/\/$/, '')}/ws/viewer?session=${encodeURIComponent(session)}&audio=1`
  }

  function connect() {
    if (ws && ws.readyState <= WebSocket.OPEN) return
    clearTimeout(reconnectTimer)
    const sock = new WebSocket(backendUrl())
    sock.binaryType = 'arraybuffer'
    ws = sock
    sock.onopen = () => { connected.value = true; error.value = null }
    sock.onclose = () => {
      if (ws !== sock) return
      connected.value = false
      ws = null
      reconnectTimer = setTimeout(connect, 2000)
    }
    sock.onmessage = (m) => {
      try { onMessage(JSON.parse(m.data)) } catch (e) { console.warn('bad message', e) }
    }
  }

  function send(data: string | ArrayBuffer) {
    if (ws?.readyState === WebSocket.OPEN) ws.send(data)
  }

  function add(u: Utterance) {
    const list = transcript.value
    if (list.length && list[list.length - 1]!.id >= u.id) {
      if (list.some(x => x.id === u.id)) return
    }
    list.push(u)
  }

  function onMessage(msg: { events?: Record<string, any>[], conversation?: Utterance[], snapshot?: Record<string, any> }) {
    if (msg.snapshot) cubeSnapshot.value = msg.snapshot
    if (msg.conversation) transcript.value = msg.conversation
    for (const ev of msg.events ?? []) {
      if (ev.type === 'listening' && micOn.value) listen.value = ev.state
      if (ev.type === 'transcript' && micOn.value) listen.value = 'idle'
      if (ev.type === 'conversation_cleared') transcript.value = []
      if (ev.utterance) add(ev.utterance)
      if (ev.say && ev.audio_b64) enqueue(ev.audio_b64, ev.say, INTERRUPTING.has(ev.type))
    }
  }

  function clearConversation() {
    send(JSON.stringify({ type: 'clear_conversation' }))
  }

  // ---------------------------------------------------------------- playback
  function enqueue(audio: string, text: string, interrupt: boolean) {
    if (!ctx || ctx.state !== 'running') return // audio not unlocked yet; text still shows
    if (interrupt) {
      playQueue = []
      if (current) { current.onended = null; current.stop(); current = null }
    }
    playQueue.push({ audio, text })
    if (!current) playNext()
  }

  async function playNext() {
    const item = playQueue.shift()
    if (!item || !ctx) {
      current = null
      speaking.value = false
      clearTimeout(resumeTimer)
      resumeTimer = setTimeout(() => { if (!current) setMicPaused(false) }, TAIL_MS)
      return
    }
    try {
      const bytes = Uint8Array.from(atob(item.audio), c => c.charCodeAt(0))
      const buf = await ctx.decodeAudioData(bytes.buffer)
      const src = ctx.createBufferSource()
      src.buffer = buf
      src.connect(ctx.destination)
      src.onended = () => { if (current === src) playNext() }
      clearTimeout(resumeTimer)
      setMicPaused(true)
      current = src
      speaking.value = true
      agentText.value = item.text
      src.start()
    } catch (e) {
      console.warn('playback failed', e)
      playNext()
    }
  }

  // ---------------------------------------------------------------- mic
  function setMicPaused(p: boolean) {
    if (p === micPaused) return
    micPaused = p
    if (micOn.value) send(JSON.stringify({ type: 'listen', action: p ? 'pause' : 'resume' }))
  }

  async function ensureAudio() {
    ctx ??= new AudioContext()
    if (ctx.state !== 'running') await ctx.resume()
    return ctx
  }

  async function startMic() {
    error.value = null
    try {
      const ac = await ensureAudio()
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      })
      if (!workletLoaded) {
        await ac.audioWorklet.addModule('/pcm-capture.worklet.js')
        workletLoaded = true
      }
      micNode = new AudioWorkletNode(ac, 'pcm-capture')
      micNode.port.onmessage = (e: MessageEvent<ArrayBuffer>) => {
        if (micPaused) return
        const pcm = new Uint8Array(e.data)
        const frame = new Uint8Array(pcm.length + 1)
        frame[0] = AUDIO
        frame.set(pcm, 1)
        send(frame.buffer)
      }
      ac.createMediaStreamSource(micStream).connect(micNode)
      micOn.value = true
      listen.value = 'idle'
      send(JSON.stringify({ type: 'listen', action: micPaused ? 'pause' : 'resume' }))
    } catch (e) {
      error.value = e instanceof Error ? e.message : String(e)
      stopMic()
    }
  }

  function stopMic() {
    micNode?.disconnect()
    micNode = null
    micStream?.getTracks().forEach(t => t.stop())
    micStream = null
    if (micOn.value) send(JSON.stringify({ type: 'listen', action: 'reset' }))
    micOn.value = false
    listen.value = 'off'
  }

  function toggleMic() {
    return micOn.value ? stopMic() : startMic()
  }

  return { connected, micOn, listen, transcript, error, connect, toggleMic, ensureAudio, clearConversation }
}
