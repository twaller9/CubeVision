// The backend's shared access token (see /api/auth). Kept in localStorage under `cv-token`.
// A `?token=...` in the page address wins: it is saved and removed from the address bar so it
// is not left in the URL (history, screenshots, shared links).

const KEY = 'cv-token'

export function readInitialToken(): string {
  try {
    const url = new URL(location.href)
    const fromUrl = url.searchParams.get('token')
    if (fromUrl !== null) {
      url.searchParams.delete('token')
      history.replaceState(history.state, '', url.pathname + url.search + url.hash)
      const t = fromUrl.trim()
      if (t) { storeToken(t); return t }
    }
  } catch { /* odd URL: fall back to storage */ }
  try { return localStorage.getItem(KEY) ?? '' } catch { return '' }
}

export function storeToken(t: string) {
  try { localStorage.setItem(KEY, t) } catch { /* private mode: kept for this page only */ }
}

export function clearStoredToken() {
  try { localStorage.removeItem(KEY) } catch { /* nothing stored */ }
}
