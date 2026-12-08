// The one connection to the backend (/ws/viewer, protocol v2) — or, with ?mock=1, to the
// in-page scripted driver, which feeds the exact same message shapes through receive().
// The snapshot is the source of truth; events are only used for animation and audio.
//
// Access token: when the server has one configured, every request carries it — fetch() as
// `Authorization: Bearer`, the WebSocket (no headers possible) and URLs the browser loads by
// itself as `?token=`. GET /api/auth (no token needed) says whether one is required and whether
// ours is valid. Without a valid one the WebSocket is not opened and `auth` is 'needed' (the
// Start screen then asks for it). Mock mode has no auth.

import type { AuthStatus, ClientMessage, ServerEvent, SimAction, Snapshot, Utterance, ViewerMessage } from '~/utils/protocol'
import { clearStoredToken, readInitialToken, storeToken } from '~/utils/accessToken'

export interface Batch { events: ServerEvent[], snapshot: Snapshot | null, fresh: boolean }
type Listener = (b: Batch) => void
/** checking = asking /api/auth; ok = connect (or connected); needed = a valid token must be entered */
export type AuthState = 'checking' | 'ok' | 'needed'

interface Transport { send(data: string | ArrayBuffer): void, close(): void, simulate?(a: SimAction): void }

let transport: Transport | null = null
let ws: WebSocket | null = null
let retry: ReturnType<typeof setTimeout> | undefined
let backoff = 500
let started = false
let live = false // started against the real server (not mock)
const listeners = new Set<Listener>()

export function useSession() {
  const snapshot = useState<Snapshot | null>('snapshot', () => null)
  const connected = useState('connected', () => false)
  const conversation = useState<Utterance[]>('conversation', () => [])
  const mock = useState('mock', () => false)
  const token = useState('access-token', () => '')
  const auth = useState<AuthState>('auth', () => 'checking')
  /** the server requires a token (null = not known yet / server unreachable) */
  const authRequired = useState<boolean | null>('auth-required', () => null)
  const tokenStored = computed(() => !!token.value)
  const config = useRuntimeConfig()

  function wsBase() {
    const configured = config.public.backendWs as string
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws'
    // "same-origin": this page is served by the backend itself (CUBEVISION_WEB_DIR), one address for both
    if (configured === 'same-origin') return `${scheme}://${location.host}`
    return (configured || `${scheme}://${location.hostname}:8000`).replace(/\/$/, '')
  }
  const session = () => (config.public.session as string) || 'default'
  const httpBase = () => wsBase().replace(/^ws/, 'http')

  // ------------------------------------------------------------------ access token
  function authHeaders(extra?: HeadersInit) {
    const h = new Headers(extra)
    if (token.value) h.set('Authorization', `Bearer ${token.value}`)
    return h
  }
  /** for URLs the browser loads by itself (<img>/<audio> src): the token as ?token= */
  function withToken(url: string) {
    if (!token.value) return url
    const u = new URL(url, location.href)
    u.searchParams.set('token', token.value)
    return u.toString()
  }
  /** fetch() a backend path with the token; a 401 sends the page back to the token screen */
  async function apiFetch(path: string, init: RequestInit = {}) {
    const r = await fetch(`${httpBase()}${path}`, { ...init, headers: authHeaders(init.headers) })
    if (r.status === 401 && live) lockOut()
    return r
  }

  /** null = the server could not be asked (down, network) */
  async function checkAuth(t = token.value): Promise<AuthStatus | null> {
    try {
      const r = await fetch(`${httpBase()}/api/auth`, {
        cache: 'no-store', headers: t ? { Authorization: `Bearer ${t}` } : {},
      })
      if (r.status === 401 || r.status === 403) return { required: true, ok: false }
      const j = await r.json().catch(() => null) as Partial<AuthStatus> | null
      if (j && typeof j.required === 'boolean') return { required: j.required, ok: j.required ? j.ok === true : true }
      // an older server without /api/auth (it answers with something else): no token there
      return r.ok ? { required: false, ok: true } : null
    } catch { return null }
  }

  /** stop talking to the server until a valid token is entered */
  function lockOut() {
    auth.value = 'needed'
    clearTimeout(retry)
    const s = ws
    ws = null
    transport = null
    connected.value = false
    s?.close()
  }

  async function authenticate() {
    auth.value = 'checking'
    const a = await checkAuth()
    if (a) authRequired.value = a.required
    if (a && !a.ok) return lockOut()
    auth.value = 'ok' // (unreachable: connect anyway, a failed socket asks again)
    connectWs()
  }

  /** from the token screen: 'ok' = saved and connecting */
  async function submitToken(raw: string): Promise<'ok' | 'rejected' | 'offline'> {
    const t = raw.trim()
    if (!t) return 'rejected'
    const a = await checkAuth(t)
    if (!a) return 'offline'
    authRequired.value = a.required
    if (!a.ok) return 'rejected'
    token.value = t
    storeToken(t)
    auth.value = 'ok'
    backoff = 500
    connectWs()
    return 'ok'
  }

  /** drop the stored token; with a server that needs one this lands on the token screen */
  async function forgetToken() {
    clearStoredToken()
    token.value = ''
    if (!live) return
    lockOut()
    await authenticate()
  }

  // ------------------------------------------------------------------ messages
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
    if (!live || auth.value !== 'ok') return
    if (ws && ws.readyState <= WebSocket.OPEN) return
    let url = `${wsBase()}/ws/viewer?session=${encodeURIComponent(session())}&audio=1`
    if (token.value) url += `&token=${encodeURIComponent(token.value)}`
    const sock = new WebSocket(url)
    sock.binaryType = 'arraybuffer'
    ws = sock
    let first = true
    let opened = false
    sock.onopen = () => { opened = true; connected.value = true; backoff = 500 }
    sock.onclose = async () => {
      if (ws !== sock) return
      ws = null
      connected.value = false
      // refused handshake (403) looks just like a down server: ask /api/auth which one it was
      if (!opened) {
        const a = await checkAuth()
        if (a) authRequired.value = a.required
        if (a && !a.ok) return lockOut()
      }
      if (auth.value !== 'ok' || ws) return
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
    token.value = readInitialToken() // also strips ?token= from the address bar
    if (new URLSearchParams(location.search).has('mock')) {
      mock.value = true
      auth.value = 'ok'
      authRequired.value = false
      const { createMockDriver } = await import('~/utils/mockDriver')
      const driver = createMockDriver(msg => receive(msg))
      transport = driver
      connected.value = true
      receive(driver.hello(), true)
      return
    }
    live = true
    window.addEventListener('online', connectWs)
    document.addEventListener('visibilitychange', () => { if (!document.hidden) connectWs() })
    await authenticate()
  }

  function send(msg: ClientMessage) { transport?.send(JSON.stringify(msg)) }
  function sendBinary(buf: ArrayBuffer) { transport?.send(buf) }
  const command = (action: 'next' | 'back' | 'repeat' | 'rescan' | 'reset') => send({ type: 'command', action })

  /** false = the server did not take it (unreachable, refused) */
  async function simulate(action: SimAction): Promise<boolean> {
    if (transport?.simulate) { transport.simulate(action); return true }
    try {
      const r = await apiFetch(`/api/${encodeURIComponent(session())}/simulate`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action }),
      })
      return r.ok
    } catch (e) { console.warn('[cubevision] simulate failed', e); return false }
  }

  function onBatch(fn: Listener) {
    listeners.add(fn)
    if (getCurrentInstance()) onBeforeUnmount(() => listeners.delete(fn))
    return () => listeners.delete(fn)
  }

  return {
    snapshot, connected, conversation, mock, start, send, sendBinary, command, simulate, onBatch, httpBase,
    auth, authRequired, tokenStored, submitToken, forgetToken, apiFetch, withToken,
  }
}
