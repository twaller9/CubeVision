// Live cube state from the backend. useConversation's /ws/viewer socket stores every
// snapshot here; LiveCube.vue draws it. simulate() drives the backend's built-in
// simulator, so the cube can be demoed without glasses or a vision model.
export function useCube() {
  const snapshot = useState<Record<string, any> | null>('cube-snapshot', () => null)
  const config = useRuntimeConfig()

  function apiBase() {
    const ws = (config.public.backendWs as string)
      || `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.hostname}:8000`
    const session = (config.public.session as string) || 'default'
    return `${ws.replace(/^ws/, 'http').replace(/\/$/, '')}/api/${encodeURIComponent(session)}`
  }

  async function simulate(action: 'live_scan' | 'next_move' | 'wrong_move' | 'scramble') {
    const r = await fetch(`${apiBase()}/simulate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action }),
    })
    return r.json()
  }

  async function reset() {
    await fetch(`${apiBase()}/reset`, { method: 'POST' })
  }

  return { snapshot, simulate, reset }
}
