<script setup lang="ts">
// Settings dialog behind the gear. The server owns settings: controls reflect snapshot.settings
// and send {"type":"settings"} changes. Modal: focus is trapped inside while open, Escape and a
// click on the backdrop close it, and focus goes back to whatever opened it.
import type { ModelKind, ModelSide, ProviderStatus, Settings, SimAction } from '~/utils/protocol'
import type { SegOption } from './SegChoice.vue'

const open = defineModel<boolean>('open', { required: true })
const { snapshot, send, simulate, mock, onBatch, authRequired, tokenStored, forgetToken } = useSession()
const autoSolve = useState('auto-solve', () => false)
const showCamera = useState('show-camera', () => false)
const showHistory = useState('show-history', () => false)

const settings = computed<Settings>(() => {
  const s = snapshot.value?.settings ?? {}
  return {
    voice_output: s.voice_output ?? 'web',
    mic_source: s.mic_source ?? 'glasses',
    level: s.level ?? 'full',
    mic: s.mic ?? 'on',
    stt: s.stt ?? 'local',
    tts: s.tts ?? 'local',
    llm: s.llm ?? 'local',
  }
})
function set<K extends keyof Settings>(k: K, v: Settings[K]) {
  if (settings.value[k] !== v) send({ type: 'settings', [k]: v } as { type: 'settings' } & Partial<Settings>)
}

// ------------------------------------------------------------------ voice + method
const VOICE_OUTPUT: SegOption<Settings['voice_output']>[] = [{ value: 'web', label: 'This device' }, { value: 'glasses', label: 'Glasses' }]
const MIC_SOURCE: SegOption<Settings['mic_source']>[] = [{ value: 'glasses', label: 'Glasses' }, { value: 'web', label: 'This device' }]
const LISTENING: SegOption<Settings['mic']>[] = [{ value: 'on', label: 'On' }, { value: 'off', label: 'Muted' }]
const METHOD: SegOption<Settings['level']>[] = [
  { value: 'full', label: 'Full', sub: 'OLL + PLL' },
  { value: '2look', label: 'Beginner', sub: '2-look' },
]
const methodHint = computed(() => settings.value.level === 'full'
  ? 'One step for the top face, one to finish. Fewer, longer moves to learn.'
  : 'Two shorter steps for the top face, two to finish. Easier to learn.')

// ------------------------------------------------------------------ models
const MODELS: { key: ModelKind, label: string, hint: string }[] = [
  { key: 'stt', label: 'Speech-to-text', hint: 'Hears what you say' },
  { key: 'tts', label: 'Voice', hint: 'Text-to-speech' },
  { key: 'llm', label: 'Language model', hint: 'Decides what the coach says' },
]
const SIDE_NAME: Record<ModelSide, string> = { local: 'Local', cloud: 'Cloud' }
const lower = (s: string) => s.charAt(0).toLowerCase() + s.slice(1)

function notConfigured(p: ProviderStatus, side: ModelSide) {
  const s = p[side]
  return s.configured === false || !s.model
}
function why(p: ProviderStatus, side: ModelSide) {
  const s = p[side]
  return lower(s.note || (notConfigured(p, side) ? 'not configured' : 'unavailable'))
}

const modelRows = computed(() => {
  const providers = snapshot.value?.voice?.providers
  return MODELS.map((m) => {
    const want = settings.value[m.key]
    const p = providers?.[m.key]
    const options: SegOption<ModelSide>[] = (['local', 'cloud'] as const).map((side) => {
      if (!p) return { value: side, label: SIDE_NAME[side] }
      const off = notConfigured(p, side)
      return {
        value: side,
        label: SIDE_NAME[side],
        sub: p[side].model || undefined,
        disabled: off,
        reason: off ? 'Not configured' : undefined,
        dot: p.using === side ? (side === want ? 'ok' : 'warn') : null,
      }
    })
    let status: { text: string, tone: 'ok' | 'warn' | 'error' } | null = null
    if (p) {
      if (p.using === want) status = { text: `Using ${want === 'local' ? 'the local' : 'the cloud'} model`, tone: 'ok' }
      else if (p.using) status = { text: `${SIDE_NAME[want]} ${why(p, want)}, using ${p.using}`, tone: 'warn' }
      else status = { text: `Not available: local ${why(p, 'local')}, cloud ${why(p, 'cloud')}`, tone: 'error' }
    }
    return { ...m, want, options, status }
  })
})

// ------------------------------------------------------------------ local models address
// The server owns it (snapshot.voice.local; absent on older servers = no row). Saving sends
// {"type":"local","url"}; the row then shows progress until a snapshot carries the new address
// and its status, or the server answers with a `warning` (bad address).
const local = computed(() => snapshot.value?.voice?.local ?? null)
const addrDraft = ref('')
const addrPending = ref<{ url: string, from: string } | null>(null)
const addrError = ref('')
let addrTimer: ReturnType<typeof setTimeout> | undefined
const norm = (u: string) => u.trim().replace(/\/+$/, '')
function looksLikeUrl(raw: string) {
  const t = raw.trim()
  if (!t || /\s/.test(t)) return false
  try {
    const u = new URL(t)
    return (u.protocol === 'http:' || u.protocol === 'https:') && !!u.hostname
  } catch { return false }
}
// follow the server's address unless the user is in the middle of typing another one
watch(() => local.value?.url, (now, before) => {
  if (now === undefined) return
  if (addrPending.value || norm(addrDraft.value) === norm(before ?? '')) addrDraft.value = now
}, { immediate: true })
const addrConfigured = computed(() => local.value?.configured !== false)
const addrChanged = computed(() => !!local.value && norm(addrDraft.value) !== norm(local.value.url))
const addrValid = computed(() => looksLikeUrl(addrDraft.value))
const canSaveAddr = computed(() => addrConfigured.value && !addrPending.value && addrChanged.value && addrValid.value)
const addrIsDefault = computed(() => !local.value || norm(local.value.url) === norm(local.value.default))
const addrStatus = computed<{ text: string, tone: 'ok' | 'error' | 'busy' | 'muted' } | null>(() => {
  const l = local.value
  if (!l) return null
  if (!addrConfigured.value) return { text: 'No key configured on the server', tone: 'muted' }
  if (addrPending.value) return { text: 'Switching and checking the address…', tone: 'busy' }
  if (addrError.value) return { text: addrError.value, tone: 'error' }
  if (addrChanged.value && addrDraft.value.trim() && !addrValid.value) return { text: 'Enter an http:// or https:// address', tone: 'muted' }
  if (l.checking) return { text: 'Checking…', tone: 'busy' }
  if (l.ok) return { text: 'Reachable', tone: 'ok' }
  const note = (l.note || 'not reachable').trim()
  return { text: note.charAt(0).toUpperCase() + note.slice(1), tone: 'error' }
})
function sendAddress(url: string, expect: string) {
  if (!local.value) return
  addrError.value = ''
  addrPending.value = { url: norm(expect), from: norm(local.value.url) } // before sending: a reply may come at once
  send({ type: 'local', url })
  clearTimeout(addrTimer)
  addrTimer = setTimeout(() => {
    if (!addrPending.value) return
    addrPending.value = null
    addrError.value = 'No answer from the server'
  }, 20000)
}
const addrInput = ref<HTMLInputElement>()
// Save / Reset turn disabled while switching: keep focus in the row instead of losing it
const focusAddr = () => nextTick(() => addrInput.value?.focus({ preventScroll: true }))
function saveAddress() {
  if (!canSaveAddr.value) return
  sendAddress(addrDraft.value.trim(), addrDraft.value)
  focusAddr()
}
function resetAddress() {
  if (!local.value || addrPending.value) return
  addrDraft.value = local.value.default
  sendAddress('', local.value.default)
  focusAddr()
}
onBatch(({ events, snapshot: snap }) => {
  const p = addrPending.value
  if (!p) return
  const warning = events.find(e => e.type === 'warning')
  if (warning) {
    addrPending.value = null
    addrError.value = warning.message || 'The server did not accept that address'
    clearTimeout(addrTimer)
    return
  }
  const l = snap?.voice?.local
  if (!l || l.checking) return
  // done once a snapshot carries the address we asked for (or any new one: the server may tidy it)
  if (norm(l.url) === p.url || norm(l.url) !== p.from) {
    addrPending.value = null
    addrDraft.value = l.url
    clearTimeout(addrTimer)
  }
})

// ------------------------------------------------------------------ access
const accessText = computed(() => {
  if (mock.value) return 'Mock backend: no token needed.'
  if (authRequired.value === true) return 'This server requires an access token.'
  if (authRequired.value === false) return 'This server does not require a token.'
  return 'Could not ask the server.'
})
function onForgetToken() {
  open.value = false
  forgetToken()
}

// ------------------------------------------------------------------ session + demo
const DEMO: [SimAction, string][] = [
  ['live_scan', 'Scramble & scan'], ['next_move', 'Right move'], ['wrong_move', 'Wrong move'], ['drop', 'Drop'], ['rescan', 'Rescan'],
]
// Full demo: the server scans and solves a virtual cube from start to finish with the real coach
// (POST simulate {"action":"demo"}). The fallback for a demonstration where the glasses or the
// camera misbehave: nothing but this page and the server is needed.
const demoOn = computed(() => !!snapshot.value?.demo)
const demoBusy = ref(false)
const demoError = ref('')
async function runDemo() {
  if (demoBusy.value) return
  demoBusy.value = true
  demoError.value = ''
  autoSolve.value = false
  const ok = await simulate('demo')
  demoBusy.value = false
  if (ok) open.value = false
  else demoError.value = 'Could not start the demo: the server did not answer'
}
const question = ref('')
function ask() {
  const text = question.value.trim()
  if (!text) return
  send({ type: 'say', text })
  question.value = ''
}
const confirmReset = ref(false)
let confirmTimer: ReturnType<typeof setTimeout> | undefined
function startOver() {
  if (!confirmReset.value) {
    confirmReset.value = true
    confirmTimer = setTimeout(() => { confirmReset.value = false }, 3000)
    return
  }
  clearTimeout(confirmTimer)
  confirmReset.value = false
  autoSolve.value = false
  send({ type: 'reset' })
}
function openConversation() {
  showHistory.value = true
  open.value = false
}

// ------------------------------------------------------------------ dialog behaviour
const panel = ref<HTMLElement>()
let returnTo: HTMLElement | null = null
const FOCUSABLE = 'button:not([disabled]), input:not([disabled]), summary, a[href], [tabindex]:not([tabindex="-1"])'
function focusables() {
  if (!panel.value) return []
  return [...panel.value.querySelectorAll<HTMLElement>(FOCUSABLE)]
    .filter(el => el.tabIndex >= 0 && el.getClientRects().length > 0)
}
function onKeydown(e: KeyboardEvent) {
  if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); open.value = false; return }
  if (e.key !== 'Tab') return
  const els = focusables()
  if (!els.length) { e.preventDefault(); panel.value?.focus(); return }
  const first = els[0]!, last = els[els.length - 1]!
  const at = document.activeElement
  if (e.shiftKey && (at === first || at === panel.value || !panel.value?.contains(at))) { e.preventDefault(); last.focus() }
  else if (!e.shiftKey && (at === last || !panel.value?.contains(at))) { e.preventDefault(); first.focus() }
}
// anything that still manages to move focus outside (a click on the drawer, a script) is pulled back
function onFocusIn(e: FocusEvent) {
  if (panel.value && !panel.value.contains(e.target as Node)) panel.value.focus({ preventScroll: true })
}
watch(open, async (on) => {
  if (on) {
    returnTo = document.activeElement as HTMLElement | null
    document.addEventListener('keydown', onKeydown, true)
    document.addEventListener('focusin', onFocusIn)
    await nextTick()
    panel.value?.focus({ preventScroll: true })
  } else {
    document.removeEventListener('keydown', onKeydown, true)
    document.removeEventListener('focusin', onFocusIn)
    clearTimeout(confirmTimer)
    confirmReset.value = false
    if (!addrPending.value && local.value) { addrDraft.value = local.value.url; addrError.value = '' }
    demoError.value = ''
    if (returnTo?.isConnected) returnTo.focus({ preventScroll: true })
    returnTo = null
  }
}, { immediate: true })
onBeforeUnmount(() => {
  document.removeEventListener('keydown', onKeydown, true)
  document.removeEventListener('focusin', onFocusIn)
  clearTimeout(confirmTimer)
  clearTimeout(addrTimer)
})

// close on a click that starts and ends on the backdrop (not a drag out of a text field)
let downOnBackdrop = false
function onBackdropDown(e: PointerEvent) { downOnBackdrop = e.target === e.currentTarget }
function onBackdropClick(e: MouseEvent) {
  if (downOnBackdrop && e.target === e.currentTarget) open.value = false
  downOnBackdrop = false
}
</script>

<template>
  <Transition name="modal" :duration="{ enter: 280, leave: 160 }">
    <div v-if="open" class="backdrop" @pointerdown="onBackdropDown" @click="onBackdropClick">
      <section ref="panel" class="panel" role="dialog" aria-modal="true" aria-labelledby="settings-title" tabindex="-1">
        <header class="head">
          <h2 id="settings-title">Settings</h2>
          <button type="button" class="x" aria-label="Close settings" @click="open = false">
            <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8" /></svg>
          </button>
        </header>

        <div class="body">
          <section class="group" aria-labelledby="g-voice">
            <h3 id="g-voice">Audio</h3>
            <div class="row">
              <div class="what"><span class="name">Coach's voice plays on</span></div>
              <SegChoice :model-value="settings.voice_output" :options="VOICE_OUTPUT" label="Coach's voice plays on" @update:model-value="set('voice_output', $event)" />
            </div>
            <div class="row">
              <div class="what"><span class="name">Microphone</span></div>
              <SegChoice :model-value="settings.mic_source" :options="MIC_SOURCE" label="Microphone" @update:model-value="set('mic_source', $event)" />
            </div>
            <div class="row">
              <div class="what">
                <span class="name">Listening</span>
                <span id="d-listening" class="desc">{{ settings.mic === 'off' ? 'Muted: the coach talks but does not listen.' : 'The coach hears you and answers.' }}</span>
              </div>
              <SegChoice :model-value="settings.mic" :options="LISTENING" label="Listening" describedby="d-listening" @update:model-value="set('mic', $event)" />
            </div>
          </section>

          <section class="group" aria-labelledby="g-models">
            <h3 id="g-models">Models</h3>
            <div v-for="m in modelRows" :key="m.key" class="row">
              <div class="what">
                <span class="name">{{ m.label }}</span>
                <span v-if="m.status" :id="`d-${m.key}`" class="status" :class="m.status.tone" aria-live="polite">{{ m.status.text }}</span>
                <span v-else :id="`d-${m.key}`" class="desc">{{ m.hint }}</span>
              </div>
              <SegChoice :model-value="m.want" :options="m.options" :label="m.label" :describedby="`d-${m.key}`" @update:model-value="set(m.key, $event)" />
            </div>
            <div v-if="local" class="row" :class="{ off: !addrConfigured }">
              <div class="what">
                <label for="local-addr" class="name">Local models address</label>
                <span v-if="addrStatus" id="d-local" class="status" :class="addrStatus.tone" aria-live="polite">{{ addrStatus.text }}</span>
              </div>
              <div class="addr">
                <form class="addr-form" novalidate @submit.prevent="saveAddress">
                  <input
                    id="local-addr" ref="addrInput" v-model="addrDraft" type="url" inputmode="url" autocomplete="off" spellcheck="false"
                    :disabled="!addrConfigured" :readonly="!!addrPending" :title="addrConfigured ? undefined : 'No key configured on the server'"
                    aria-describedby="d-local" :aria-invalid="addrChanged && addrDraft.trim() && !addrValid ? 'true' : undefined"
                    @input="addrError = ''"
                  >
                  <button type="submit" class="ghost save" :disabled="!canSaveAddr">{{ addrPending ? 'Saving…' : 'Save' }}</button>
                </form>
                <button v-if="addrConfigured && !addrIsDefault" type="button" class="link" :disabled="!!addrPending" :title="local.default" @click="resetAddress">Reset to default</button>
              </div>
            </div>
          </section>

          <section class="group" aria-labelledby="g-coaching">
            <h3 id="g-coaching">Coaching</h3>
            <div class="row">
              <div class="what">
                <span class="name">Last layer method</span>
                <span id="d-method" class="desc">{{ methodHint }}</span>
              </div>
              <SegChoice :model-value="settings.level" :options="METHOD" label="Last layer method" describedby="d-method" @update:model-value="set('level', $event)" />
            </div>
            <div class="actions">
              <button type="button" class="ghost" @click="openConversation">Conversation</button>
              <button type="button" class="ghost" :class="{ danger: confirmReset }" @click="startOver">{{ confirmReset ? 'Click again to start over' : 'Start over' }}</button>
            </div>
          </section>

          <section class="group" aria-labelledby="g-demo">
            <h3 id="g-demo">Demo</h3>
            <div class="row">
              <div class="what">
                <span class="name">Full demo</span>
                <span v-if="demoError" id="d-demo" class="status error" role="alert">{{ demoError }}</span>
                <span v-else id="d-demo" class="desc">{{ demoOn ? 'Running on a virtual cube. Start over ends it.' : 'Scans and solves a virtual cube from start to finish. No glasses needed.' }}</span>
              </div>
              <div class="end">
                <button type="button" class="ghost" :disabled="demoBusy" aria-describedby="d-demo" @click="runDemo">{{ demoBusy ? 'Starting…' : demoOn ? 'Restart demo' : 'Run demo' }}</button>
              </div>
            </div>
          </section>

          <section class="group" aria-labelledby="g-server">
            <h3 id="g-server">Server</h3>
            <div class="row">
              <div class="what">
                <span class="name">Access</span>
                <span class="desc">{{ accessText }}</span>
              </div>
              <div v-if="tokenStored && !mock" class="end">
                <button type="button" class="ghost" @click="onForgetToken">Forget token</button>
              </div>
            </div>
          </section>

          <details class="group demo" :open="mock">
            <summary>Demo tools{{ mock ? ' · mock backend' : '' }}</summary>
            <div class="demo-grid">
              <button v-for="[a, t] in DEMO" :key="a" type="button" class="ghost sm" @click="simulate(a)">{{ t }}</button>
            </div>
            <div class="toggles">
              <label class="toggle"><input v-model="autoSolve" type="checkbox"><span>Auto-solve</span></label>
              <label class="toggle"><input v-model="showCamera" type="checkbox"><span>Camera feed</span></label>
            </div>
            <form class="ask" @submit.prevent="ask">
              <input v-model="question" type="text" placeholder="Ask the coach…" aria-label="Ask the coach">
              <button type="submit" class="ghost sm" :disabled="!question.trim()">Ask</button>
            </form>
          </details>
        </div>
      </section>
    </div>
  </Transition>
</template>

<style scoped>
.backdrop {
  position: absolute; inset: 0; z-index: 40;
  display: grid; place-items: center; padding: 16px;
  background: rgba(6, 6, 7, 0.62);
  backdrop-filter: blur(3px); -webkit-backdrop-filter: blur(3px);
}
.panel {
  width: min(640px, 100%); max-height: calc(100dvh - 32px);
  display: flex; flex-direction: column;
  background: var(--bg-sheet); border: 1px solid var(--line); border-radius: 18px;
  box-shadow: 0 40px 100px -30px rgba(0, 0, 0, 0.9);
  outline: none;
}
.head {
  flex-shrink: 0; display: flex; align-items: center; justify-content: space-between;
  padding: 16px 16px 12px 24px; border-bottom: 1px solid var(--line);
}
.head h2 { margin: 0; font-family: var(--font-display); font-weight: 600; font-size: 17px; letter-spacing: -0.01em; }
.x {
  width: 32px; height: 32px; border-radius: 9px; border: 0; background: transparent; color: var(--text-2);
  display: grid; place-items: center; transition: background-color 0.2s, color 0.2s;
}
.x:hover { background: rgba(255, 255, 255, 0.06); color: var(--text); }
.x svg { width: 14px; height: 14px; fill: none; stroke: currentColor; stroke-width: 1.6; stroke-linecap: round; }
.body { overflow: auto; overscroll-behavior: contain; padding: 4px 24px 20px; }

.group { padding: 16px 0 6px; }
.group + .group { border-top: 1px solid var(--line); }
.group h3 { margin: 0 0 6px; font-size: 12.5px; font-weight: 500; color: var(--text-3); }
.row {
  display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.4fr); align-items: center; gap: 8px 20px;
  padding: 8px 0;
}
.what { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.name { font-size: 13.5px; color: var(--text); }
.desc, .status { font-size: 12px; line-height: 1.4; color: var(--text-3); }
.status { display: inline-flex; align-items: baseline; gap: 6px; }
.status::before { content: ""; flex-shrink: 0; width: 6px; height: 6px; border-radius: 50%; background: currentColor; transform: translateY(-1px); }
.status.ok { color: var(--text-2); }
.status.ok::before { background: var(--ok); }
.status.warn { color: var(--undo); }
.status.error { color: var(--error); }
.status.muted { color: var(--text-3); }
.status.busy::before { background: var(--text-2); animation: blink 1s ease-in-out infinite alternate; }
@keyframes blink { from { opacity: 0.25; } to { opacity: 1; } }
label.name { cursor: default; }

.addr { display: flex; flex-direction: column; align-items: flex-end; gap: 4px; min-width: 0; }
.addr-form { display: flex; gap: 6px; width: 100%; }
.addr-form input {
  flex: 1; min-width: 0; height: 34px; padding: 0 10px; border-radius: 9px;
  border: 1px solid var(--line-strong); background: #0e0e10; font-size: 12.5px;
  text-overflow: ellipsis; transition: border-color 0.2s, opacity 0.2s;
}
.addr-form input:focus-visible { outline: none; border-color: rgba(243, 242, 238, 0.7); }
.addr-form input[aria-invalid="true"] { border-color: var(--undo); }
.addr-form input:disabled { opacity: 0.45; cursor: not-allowed; }
.addr-form input:read-only { color: var(--text-2); }
.ghost.save { flex-shrink: 0; min-width: 64px; }
.link {
  border: 0; background: none; padding: 2px 2px; border-radius: 4px;
  font-size: 12px; color: var(--text-2); text-decoration: underline; text-underline-offset: 2px; text-decoration-color: var(--line-strong);
}
.link:hover:not(:disabled) { color: var(--text); }
.link:disabled { opacity: 0.4; cursor: default; }
.end { display: flex; justify-content: flex-end; }

.actions { display: flex; gap: 8px; padding: 10px 0 6px; }
.actions .ghost { flex: 1; }
.ghost {
  height: 34px; padding: 0 12px; border-radius: 9px; border: 1px solid var(--line-strong);
  background: transparent; color: var(--text); font-size: 13px; font-weight: 500;
  transition: background-color 0.2s, border-color 0.2s, color 0.2s;
}
.ghost:hover:not(:disabled) { background: rgba(255, 255, 255, 0.05); }
.ghost:disabled { opacity: 0.4; cursor: default; }
.ghost.danger { border-color: var(--error); color: var(--error); }
.ghost.sm { height: 30px; font-size: 12.5px; padding: 0 10px; }

.demo summary {
  font-size: 12.5px; font-weight: 500; color: var(--text-3); cursor: pointer; list-style: none;
  display: flex; align-items: center; gap: 8px; border-radius: 6px; width: fit-content;
}
.demo summary:hover { color: var(--text-2); }
.demo summary::-webkit-details-marker { display: none; }
.demo summary::before { content: ""; width: 6px; height: 6px; border-right: 1.5px solid currentColor; border-bottom: 1.5px solid currentColor; transform: rotate(-45deg); transition: transform 0.2s; }
.demo[open] summary::before { transform: rotate(45deg); }
.demo-grid { display: flex; flex-wrap: wrap; gap: 6px; margin: 14px 0 8px; }
.toggles { display: flex; flex-wrap: wrap; gap: 0 24px; }
.toggle { display: flex; align-items: center; gap: 9px; font-size: 13px; color: var(--text-2); padding: 5px 0; cursor: pointer; }
.toggle input { appearance: none; width: 30px; height: 18px; border-radius: 9px; background: #2a2a2d; position: relative; margin: 0; transition: background-color 0.2s; cursor: pointer; flex-shrink: 0; }
.toggle input::after { content: ""; position: absolute; top: 2px; left: 2px; width: 14px; height: 14px; border-radius: 50%; background: var(--text-2); transition: transform 0.2s var(--ease-out), background-color 0.2s; }
.toggle input:checked { background: var(--text); }
.toggle input:checked::after { transform: translateX(12px); background: var(--bg); }
.ask { display: flex; gap: 6px; margin: 8px 0 4px; max-width: 420px; }
.ask input {
  flex: 1; min-width: 0; height: 30px; padding: 0 10px; border-radius: 9px;
  border: 1px solid var(--line-strong); background: #0e0e10; font-size: 13px;
}
.ask input::placeholder { color: var(--text-3); }

/* transitions */
.modal-enter-active { transition: opacity 0.2s ease-out; }
.modal-leave-active { transition: opacity 0.16s ease-in; }
.modal-enter-from, .modal-leave-to { opacity: 0; }
.modal-enter-active .panel { transition: transform 0.28s var(--ease-out); }
.modal-leave-active .panel { transition: transform 0.16s ease-in; }
.modal-enter-from .panel { transform: translateY(10px) scale(0.985); }
.modal-leave-to .panel { transform: translateY(4px) scale(0.99); }

@media (max-width: 600px) {
  .backdrop { padding: 10px; }
  .panel { max-height: calc(100dvh - 20px); border-radius: 16px; }
  .head { padding: 12px 10px 10px 18px; }
  .body { padding: 0 18px 16px; }
  .row { grid-template-columns: minmax(0, 1fr); }
}
</style>
