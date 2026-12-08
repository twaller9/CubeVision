// Text that changes faster than people can read (vision updates arrive ~5x a second) is held
// on screen long enough to read: a new value replaces the shown one only after the shown one
// has been up for its reading time. Values arriving in the meantime are coalesced (the newest
// wins when the time is up). Identical values never restart the clock.

import type { Ref } from 'vue'

/** About how long a line needs on screen: 1 s + 0.3 s per word, at least `min` ms. */
export function readingMs(text: string, min = 3000) {
  const words = text.trim() ? text.trim().split(/\s+/).length : 0
  return Math.max(min, 1000 + words * 300)
}

export interface Held { shown: Ref<string>, set(text: string): void, dispose(): void }

export function heldText(min = 3000): Held {
  const shown = ref('')
  let since = 0
  let pending: string | null = null
  let timer: ReturnType<typeof setTimeout> | undefined
  function show(t: string) { shown.value = t; since = Date.now(); pending = null }
  function set(text: string) {
    if (text === shown.value) { pending = null; return }
    const left = since + readingMs(shown.value, min) - Date.now()
    if (!shown.value || left <= 0) { clearTimeout(timer); timer = undefined; show(text); return }
    pending = text
    if (!timer) {
      timer = setTimeout(() => { timer = undefined; if (pending !== null) show(pending) }, left)
    }
  }
  return { shown, set, dispose: () => clearTimeout(timer) }
}
