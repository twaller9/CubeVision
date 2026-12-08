// The one connection to the backend (/ws/viewer, protocol v2) — or, with ?mock=1, to the
// in-page scripted driver, which feeds the exact same message shapes through receive().
// The snapshot is the source of truth; events are only used for animation and audio.

import type { ClientMessage, ServerEvent, SimAction, Snapshot, Utterance, ViewerMessage } from '~/utils/protocol'

export interface Batch { events: ServerEvent[], snapshot: Snapshot | null, fresh: boolean }
type Listener = (b: Batch) => void

interface Transport { send(data: string | ArrayBuffer): void, close(): void, simulate?(a: SimAction): void }

let transport: Transport | null = null
let ws: WebSocket | null = null
let retry: ReturnType<typeof setTimeout> | undefined
let backoff = 500
let started = false
const listeners = new Set<Listener>()

export function useSession() {
  const snapshot = useState<Snapshot | null>('snapshot', () => null)
  const connected = useState('connected', () => false)
  const conversation = useState<Utterance[]>('conversation', () => [])
  const mock = useState('mock', () => false)
  const config = useRuntimeConfig()

  function wsBase() {
    const configured = config.public.backendWs as string
    return (configured || `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.hostname}:8000`).replace(/\/$/, '')
  }
  const session = () => (config.public.session as string) || 'default'
  const httpBase = () => wsBase().replace(/^ws/, 'http')

  function addUtterance(u: Utterance) {
    const list = conversation.value
    if (list.some(x => x.id === u.id)) return
    list.push(u)
    if (list.length > 200) list.splice(0, list.length - 200)
  }

  function receive(msg: ViewerMessage, fresh = false) {
    if (msg.conversation) conversation.value = [...msg.conversation]
    const events = msg.events ?? []
    for (const ev of events) {
      if (ev.type === 'conversation_cleared') conversation.value = []
      if ((ev.type === 'speech' || ev.type === 'transcript') && ev.utterance) addUtterance(ev.utterance)
    }
    const batch: Batch = { events, snapshot: msg.snapshot ?? null, fresh }
    // listeners first (they diff against the previous snapshot), then publish
    listeners.forEach(fn => fn(batch))
    if (msg.snapshot) snapshot.value = msg.snapshot
  }

  function connectWs() {
    clearTimeout(retry)
    if (ws && ws.readyState <= WebSocket.OPEN) return
    const sock = new WebSocket(`${wsBase()}/ws/viewer?session=${encodeURIComponent(session())}&audio=1`)
    sock.binaryType = 'arraybuffer'
    ws = sock
    let first = true
    sock.onopen = () => { connected.value = true; backoff = 500 }
    sock.onclose = () => {
      if (ws !== sock) return
      ws = null
      connected.value = false
      retry = setTimeout(connectWs, backoff)
      backoff = Math.min(5000, backoff * 1.6)
    }
    sock.onmessage = (m) => {
      if (typeof m.data !== 'string') return
      let msg: ViewerMessage
      try { msg = JSON.parse(m.data) } catch (e) { console.warn('[cubevision] bad message', e); return }
      receive(msg, first) // first message after (re)connect: re-render purely from the snapshot
      first = false
    }
    transport = {
      send: d => { if (ws?.readyState === WebSocket.OPEN) ws.send(d) },
      close: () => { ws = null; sock.close() },
    }
  }

  async function start() {
    if (started) return
    started = true
    if (new URLSearchParams(location.search).has('mock')) {
      mock.value = true
      const { createMockDriver } = await import('~/utils/mockDriver')
      const driver = createMockDriver(msg => receive(msg))
      transport = driver
      connected.value = true
      receive(driver.hello(), true)
      return
    }
    connectWs()
    window.addEventListener('online', connectWs)
    document.addEventListener('visibilitychange', () => { if (!document.hidden) connectWs() })
  }

  function send(msg: ClientMessage) { transport?.send(JSON.stringify(msg)) }
  function sendBinary(buf: ArrayBuffer) { transport?.send(buf) }
  const command = (action: 'next' | 'back' | 'repeat' | 'rescan' | 'reset') => send({ type: 'command', action })

  async function simulate(action: SimAction) {
    if (transport?.simulate) return transport.simulate(action)
    try {
      await fetch(`${httpBase()}/api/${encodeURIComponent(session())}/simulate`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action }),
      })
    } catch (e) { console.warn('[cubevision] simulate failed', e) }
  }

  function onBatch(fn: Listener) {
    listeners.add(fn)
    if (getCurrentInstance()) onBeforeUnmount(() => listeners.delete(fn))
    return () => listeners.delete(fn)
  }

  return { snapshot, connected, conversation, mock, start, send, sendBinary, command, simulate, onBatch, httpBase }
}
