<script setup lang="ts">
import type { Breakdown, VoiceState } from '~/utils/protocol'

useHead({ title: 'CubeVision' })

const session = useSession()
const { snapshot, connected, mock, command, send, simulate, onBatch, auth } = session
const voice = useVoice()
const { unlocked, micLive } = voice

const autoSolve = useState('auto-solve', () => false)
const showCamera = useState('show-camera', () => false)
const showHistory = useState('show-history', () => false)
const settingsOpen = ref(false)
const statusOpen = ref(false)

const phase = computed(() => snapshot.value?.phase ?? 'scanning')
const next = computed(() => (phase.value === 'solving' ? snapshot.value?.next ?? null : null))
// "Why this move?" panel (left side while solving)
const moveCtx = computed(() => (gateDone.value ? explainMove(snapshot.value as Parameters<typeof explainMove>[0]) : null))
const whyOpen = ref(false)
const whyEl = ref<{ $el?: HTMLElement }>()
const feedEl = ref<{ $el?: HTMLElement }>()
const voiceState = computed<VoiceState>(() => liveVoice.value ?? snapshot.value?.voice?.state ?? 'idle')

// ------------------------------------------------------------------ transient UI from events
const liveVoice = ref<VoiceState | null>(null)
const coach = ref<{ text: string, kind: string, at: number } | null>(null)
const aside = ref('')
const userLine = ref('')
const alert = ref<{ text: string, tone: 'error' | 'warn', key: number } | null>(null)
const stepToast = ref<{ label: string, key: number } | null>(null)
const breakdown = ref<Breakdown | null>(null)
const confetti = ref<{ fire: () => void }>()
const timers: Record<string, ReturnType<typeof setTimeout> | undefined> = {}
function later(name: string, ms: number, fn: () => void) {
  clearTimeout(timers[name])
  timers[name] = setTimeout(fn, ms)
}
function flash(text: string, tone: 'error' | 'warn', ms = 3500) {
  alert.value = { text, tone, key: Date.now() }
  later('alert', ms, () => { alert.value = null })
}

onBatch(({ events, snapshot: snap, fresh }) => {
  if (snap) liveVoice.value = null
  if (fresh) {
    aside.value = ''
    breakdown.value = snap?.breakdown ?? null
    coach.value = snap?.caption ? { text: snap.caption, kind: 'coach', at: Date.now() } : null
  }
  for (const ev of events) {
    switch (ev.type) {
      case 'speech': {
        coach.value = { text: ev.text, kind: ev.kind, at: Date.now() }
        const instr = snap?.next?.say ?? snapshot.value?.next?.say ?? ''
        const solving = (snap?.phase ?? phase.value) === 'solving'
        // During solving the big line is the instruction; other coach lines show above it.
        const extra = instr ? ev.text.replace(instr, '').trim() : ev.text
        if (solving && extra && ev.kind !== 'coach') {
          aside.value = extra
          later('aside', Math.max(6000, ev.text.length * 70), () => { aside.value = '' })
        } else if (solving) aside.value = ''
        break
      }
      case 'voice': liveVoice.value = ev.state; break
      case 'transcript':
        userLine.value = ev.text
        later('user', ev.final ? 3200 : 6000, () => { userLine.value = '' })
        break
      case 'off_track':
        flash('Not quite', 'error')
        break
      case 'lost':
        flash('Lost track of the cube', 'warn', 4500)
        aside.value = ''
        break
      case 'solved':
        stepToast.value = null
        clearTimeout(timers.toast)
        breakdown.value = ev.breakdown
        aside.value = ''
        nextTick(() => confetti.value?.fire())
        break
      case 'warning':
        flash(ev.message, 'warn', 5000)
        break
      case 'reset':
        breakdown.value = null
        aside.value = ''
        coach.value = null
        autoSolve.value = false
        break
    }
  }
  if (snap?.phase === 'solved' && snap.breakdown) breakdown.value = snap.breakdown
  if (snap && snap.phase !== 'solved' && breakdown.value) breakdown.value = null
})

function onStepDone(label: string) {
  if (phase.value === 'solved') return // the solved card says it
  stepToast.value = { label, key: Date.now() }
  later('toast', 2100, () => { stepToast.value = null })
}

const mainLine = computed(() => {
  const s = snapshot.value
  if (!s) return connected.value ? '' : 'Connecting…'
  if (s.phase === 'solving' && s.next?.say) return s.next.say
  return coach.value?.text || s.caption || (s.phase === 'scanning' ? 'Hold your cube up and turn it slowly.' : '')
})

// ------------------------------------------------------------------ scan checklist
// The coach only speaks now and then while scanning; this keeps the next step on screen.
const SIDE_ORDER = ['W', 'Y', 'G', 'B', 'R', 'O']
const SIDE_NAMES: Record<string, string> = { W: 'white', Y: 'yellow', R: 'red', O: 'orange', G: 'green', B: 'blue' }
const scanGuide = computed(() => {
  const s = snapshot.value
  if (!s || s.phase !== 'scanning' || !gateDone.value) return null
  const state = s.display_state ?? ''
  const missing = s.missing ?? []
  const faces = SIDE_ORDER.map((c) => {
    if (missing.includes(c)) return { c, n: 0 }
    const fi = [0, 1, 2, 3, 4, 5].find(i => state[i * 9 + 4] === c)
    const n = fi === undefined ? 0 : [...state.slice(fi * 9, fi * 9 + 9)].filter(ch => ch !== '?').length
    return { c, n }
  })
  const known = faces.reduce((a, f) => a + f.n, 0)
  let next = ''
  if (known && missing.length) next = `Next: show me the ${SIDE_NAMES[missing[0]!] ?? missing[0]} side`
  else if (known) {
    const low = faces.filter(f => f.n < 9).sort((a, b) => a.n - b.n)[0]
    if (low) next = `Almost there: hold the ${SIDE_NAMES[low.c]} side steady for a second`
  }
  return { faces, next }
})

// ------------------------------------------------------------------ status
const clients = computed(() => snapshot.value?.clients ?? {})
// the web mic only captures while the AudioContext runs (after a reload it waits for a click)
const micOn = computed(() => !voice.muted.value && (voice.micSourceSetting.value === 'web' ? micLive.value && voice.audioRunning.value : !!clients.value.device_mic))
const soundPaused = computed(() => gateDone.value && !voice.audioRunning.value
  && (voice.voiceOutput.value === 'web' || voice.webMicWanted.value))
// "Tap" on touch screens, "Click" with a mouse
const touch = ref(false)
onMounted(() => { touch.value = matchMedia('(pointer: coarse)').matches })
const pausedHint = computed(() => {
  const verb = touch.value ? 'Tap' : 'Click'
  return voice.voiceOutput.value === 'web'
    ? (voice.webMicWanted.value ? `${verb} anywhere to turn the coach's voice and the mic on` : `${verb} anywhere to turn the coach's voice on`)
    : `${verb} anywhere to turn the mic on`
})
const micProblem = computed(() => gateDone.value && voice.webMicWanted.value && voice.micError.value
  ? `Mic unavailable: ${voice.micError.value}` : '')
const demoRun = computed(() => gateDone.value && !!snapshot.value?.demo)
const glassesHint = computed(() => connected.value && !mock.value && snapshot.value && !clients.value.device && !demoRun.value)
const statusItems = computed(() => [
  { key: 'link', on: connected.value, label: connected.value ? 'Connected' : 'Reconnecting…', alarm: !connected.value },
  { key: 'glasses', on: !!clients.value.device, label: clients.value.device ? 'Glasses connected' : 'Glasses not connected' },
  { key: 'camera', on: !!clients.value.camera, label: clients.value.camera ? 'Camera live' : 'No camera frames' },
  { key: 'mic', on: micOn.value, label: micOn.value ? `Mic live (${voice.micSourceSetting.value === 'web' ? 'this device' : 'glasses'})` : voice.muted.value ? 'Mic muted' : 'Mic off' },
])

// ------------------------------------------------------------------ start gate
const gateDone = ref(false)
async function start() {
  if (auth.value !== 'ok') return
  await voice.unlock()
  gateDone.value = true
  // shared: the phone starts the glasses too (right after the token screen the socket may still be opening)
  if (connected.value) send({ type: 'start' })
  else {
    const stop = watch(connected, (c) => { if (c) { stop(); send({ type: 'start' }) } })
    setTimeout(stop, 15000)
  }
}

// ------------------------------------------------------------------ access token
// The server wants a token we do not have (at start, a 401, or a refused socket): the Start
// screen asks for it instead, and nothing else talks to the server until it is accepted.
const needToken = computed(() => auth.value === 'needed')
const tokenDraft = ref('')
const tokenError = ref('')
const tokenBusy = ref(false)
const tokenInput = ref<HTMLInputElement>()
watch(needToken, async (on) => {
  if (!on) return
  gateDone.value = false
  settingsOpen.value = false
  showHistory.value = false
  autoSolve.value = false
  tokenDraft.value = ''
  tokenError.value = ''
  await nextTick()
  tokenInput.value?.focus()
}, { immediate: true })
async function submitToken() {
  if (tokenBusy.value || !tokenDraft.value.trim()) return
  tokenBusy.value = true
  tokenError.value = ''
  const r = await session.submitToken(tokenDraft.value)
  tokenBusy.value = false
  if (r === 'ok') { tokenDraft.value = ''; return }
  tokenError.value = r === 'rejected' ? 'That token was not accepted' : 'Could not reach the server. Try again.'
  await nextTick()
  tokenInput.value?.select()
}
// Start pressed on the phone (or another page): pass the gate here as well. There is no click
// on this page, so the browser may keep sound paused until one (the page then says so).
// "Start over" (here, on the phone or by voice), or the phone released / unlinked the glasses:
// back to the Start screen.
function backToStart() {
  if (!gateDone.value) return
  gateDone.value = false
  settingsOpen.value = false
  statusOpen.value = false
  showHistory.value = false
  autoSolve.value = false
}
onBatch(({ events }) => {
  // (a reset marked `demo` is the full demo starting on a fresh cube: stay here and watch it)
  if (events.some(e => (e.type === 'reset' && !e.demo) || e.type === 'stop')) backToStart()
})
// The page mirrors the session: started = running (no gate), not started = the Start screen.
watch(() => snapshot.value?.started, (on) => {
  if (on === false) return backToStart()
  if (!on || gateDone.value) return
  gateDone.value = true
  unlocked.value = true
  voice.ensureCtx().resume().catch(() => {})
  if (voice.webMicWanted.value) voice.startMic()
})
/** Stop without starting over: the glasses are released and the coach goes quiet; Start resumes. */
function stopSession() {
  send({ type: 'stop' })
  backToStart()
}
onMounted(async () => {
  voice.wire()
  await session.start()
  // (whether the Start screen shows is decided by snapshot.started, see the watcher above; the
  // mock backend has no such state, so a remembered unlock skips its gate as before)
  if (mock.value && voice.rememberedUnlock()) {
    gateDone.value = true
    unlocked.value = true
    voice.ensureCtx()
    if (voice.webMicWanted.value) voice.startMic()
  }
})

// ------------------------------------------------------------------ keyboard + demo auto-solve
function onKey(e: KeyboardEvent) {
  const t = e.target as HTMLElement | null
  if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return
  if (e.metaKey || e.ctrlKey || e.altKey) return
  if (settingsOpen.value) return // the settings dialog handles its own keys (Escape closes it)
  if (needToken.value) return // the token form handles its own keys
  if (!gateDone.value) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); start() } return }
  if (e.key === ' ' || e.key === 'ArrowRight') { e.preventDefault(); command('next') }
  else if (e.key === 'ArrowLeft') { e.preventDefault(); command('back') }
  else if (e.key === 'r' || e.key === 'R') command('repeat')
  else if (e.key === 'Escape') { statusOpen.value = false; showHistory.value = false }
}
onMounted(() => window.addEventListener('keydown', onKey))
onBeforeUnmount(() => {
  window.removeEventListener('keydown', onKey)
  Object.values(timers).forEach(clearTimeout)
  clearInterval(autoTimer)
})

let autoTimer: ReturnType<typeof setInterval> | undefined
let simBusy = false
watch(autoSolve, (on) => {
  clearInterval(autoTimer)
  if (on) {
    autoTimer = setInterval(() => {
      if (phase.value !== 'solving' || simBusy) return // never overlap two simulated moves
      simBusy = true
      Promise.resolve(simulate('next_move')).finally(() => { simBusy = false })
    }, 1200)
  }
})
watch(phase, (p) => { if (p === 'solved') autoSolve.value = false })

function goAgain() { send({ type: 'reset' }) }

const solvedShown = computed(() => phase.value === 'solved' && !!breakdown.value)
const wide = ref(true)
onMounted(() => {
  const mq = matchMedia('(min-width: 760px)')
  wide.value = mq.matches
  mq.addEventListener('change', e => { wide.value = e.matches })
})

// The cube is fitted into whatever space the top bar, caption and solved card leave free.
const topEl = ref<HTMLElement>()
const bottomEl = ref<HTMLElement>()
const frame = ref({ top: 90, right: 0, bottom: 220, left: 0 })
let measureRaf = 0
function measure() {
  cancelAnimationFrame(measureRaf)
  measureRaf = requestAnimationFrame(() => {
    const H = window.innerHeight, W = window.innerWidth
    const top = (topEl.value?.getBoundingClientRect().bottom ?? 60) + 14
    const content = bottomEl.value?.firstElementChild as HTMLElement | null
    const r = content?.getBoundingClientRect()
    let bottom = 40, right = 0
    if (r && r.height && !(solvedShown.value && !cardReady.value)) {
      if (solvedShown.value && wide.value) right = W - r.left + 24
      else bottom = H - r.top + 18
    }
    if (!solvedShown.value || !cardReady.value) bottom = Math.max(bottom, Math.min(H * 0.24, 200)) // keep a stable floor
    // wide screens: when the "why" panel is open, the cube moves right to make room for it
    // narrow screens: the cube starts below the collapsed panel (opened, it overlays the cube)
    let left = 0, topWhy = top
    const why = whyEl.value?.$el
    const wr = moveCtx.value && why?.getBoundingClientRect ? why.getBoundingClientRect() : null
    if (wr?.width) {
      if (wide.value && whyOpen.value) left = wr.right + 16
      else if (!wide.value && !whyOpen.value) topWhy = Math.max(top, wr.bottom + 12)
    }
    // wide screens: the open "Live vision" panel takes the right side
    const fr = feedEl.value?.$el?.getBoundingClientRect?.()
    if (wide.value && showCamera.value && fr?.width && !solvedShown.value) right = Math.max(right, W - fr.left + 16)
    frame.value = { top: topWhy, right, bottom, left }
  })
}
let ro: ResizeObserver | undefined
onMounted(() => {
  ro = new ResizeObserver(measure)
  if (topEl.value) ro.observe(topEl.value)
  if (bottomEl.value) ro.observe(bottomEl.value)
  window.addEventListener('resize', measure)
  measure()
})
onBeforeUnmount(() => { ro?.disconnect(); window.removeEventListener('resize', measure); cancelAnimationFrame(measureRaf) })
// solved: cube + confetti first, then the card slides in and the cube makes room
const cardReady = ref(false)
watch(solvedShown, (on) => {
  cardReady.value = false
  if (on) later('card', 1500, () => { cardReady.value = true; measure() })
  else measure()
})
watch(wide, measure) // after the card has swapped in
watch([whyOpen, () => !!moveCtx.value, showCamera, gateDone], () => nextTick(measure))
// Side panels (left "Why", right "Live vision") are clamp(240px, 24vw, 320px) wide. If both open
// would leave the cube less than 400px in the middle, opening one closes the other.
function bothDontFit() {
  const W = window.innerWidth
  const panel = Math.min(320, Math.max(240, W * 0.24))
  return W - 2 * (24 + panel + 16) < 400
}
watch(whyOpen, (on) => { if (on && showCamera.value && bothDontFit()) showCamera.value = false })
watch(showCamera, (on) => { if (on && whyOpen.value && moveCtx.value && bothDontFit()) whyOpen.value = false })

// close the status list on outside click
const statusEl = ref<HTMLElement>()
function onDocDown(e: PointerEvent) {
  if (statusOpen.value && statusEl.value && !statusEl.value.contains(e.target as Node)) statusOpen.value = false
}
onMounted(() => document.addEventListener('pointerdown', onDocDown))
onBeforeUnmount(() => document.removeEventListener('pointerdown', onDocDown))
</script>

<template>
  <main class="app" :class="[phase, { gated: !gateDone || needToken }]">
    <CubeStage :frame="frame" @step-done="onStepDone" />

    <header ref="topEl" class="top">
      <div class="brand">
        <span class="mark" aria-hidden="true"><i /><i /><i /><i /></span>
        <span class="word">CubeVision</span>
      </div>
      <PhaseRail class="rail" :snap="snapshot" />
      <div ref="statusEl" class="right">
        <button v-if="gateDone" type="button" class="stop" title="Stop: release the glasses and go back to Start (the solve is kept)" @click="stopSession">Stop</button>
        <button type="button" class="status-btn" :aria-expanded="statusOpen" aria-label="Connection status" @click="statusOpen = !statusOpen">
        <ul class="status">
          <li v-for="s in statusItems" :key="s.key" :class="{ on: s.on, alarm: s.alarm }" :title="s.label">
            <svg v-if="s.key === 'link'" viewBox="0 0 16 16"><circle cx="8" cy="8" r="3" /></svg>
            <svg v-else-if="s.key === 'glasses'" viewBox="0 0 16 16"><circle cx="4.5" cy="9" r="2.6" /><circle cx="11.5" cy="9" r="2.6" /><path d="M7.1 8.6c.6-.5 1.2-.5 1.8 0M1.9 8.4 1 6.2M14.1 8.4 15 6.2" /></svg>
            <svg v-else-if="s.key === 'camera'" viewBox="0 0 16 16"><rect x="1.5" y="4" width="9" height="8" rx="2" /><path d="m10.5 7 4-2v6l-4-2" /></svg>
            <svg v-else viewBox="0 0 16 16"><rect x="5.5" y="1.5" width="5" height="8.5" rx="2.5" /><path d="M3 8a5 5 0 0 0 10 0M8 13v2" /></svg>
          </li>
        </ul>
        </button>
        <Transition name="pop">
          <ul v-if="statusOpen" class="status-list" role="status">
            <li v-for="s in statusItems" :key="s.key" :class="{ on: s.on, alarm: s.alarm }">
              <i aria-hidden="true" />{{ s.label }}
            </li>
          </ul>
        </Transition>
        <button type="button" class="icon" :class="{ open: settingsOpen }" aria-label="Settings" aria-haspopup="dialog" :aria-expanded="settingsOpen" @click="statusOpen = false; settingsOpen = true">
          <svg viewBox="0 0 20 20"><path d="M3 6h8M15 6h2M3 14h2M9 14h8" /><circle cx="13" cy="6" r="2" /><circle cx="7" cy="14" r="2" /></svg>
        </button>
      </div>
    </header>

    <Transition name="toast">
      <div v-if="stepToast" :key="stepToast.key" class="toast" role="status">
        <span class="toast-label">{{ stepToast.label }}</span>
        <span class="toast-line" />
      </div>
    </Transition>

    <footer ref="bottomEl" class="bottom">
      <Transition name="swap" mode="out-in">
        <div v-if="solvedShown" key="solved" class="solved-wrap">
          <SolvedCard :breakdown="breakdown" @again="goAgain" />
        </div>
        <CoachCaption
          v-else key="caption"
          :main="mainLine" :move="next" :aside="aside" :user="userLine" :voice="voiceState" :alert="alert"
          :scan="scanGuide"
        />
      </Transition>
    </footer>

    <nav v-if="phase === 'solving' && gateDone" class="controls" aria-label="Move controls">
      <button type="button" class="icon sm" title="Back (←)" aria-label="Back" @click="command('back')">
        <svg viewBox="0 0 20 20"><path d="M12 5 7 10l5 5" /></svg>
      </button>
      <button type="button" class="icon sm" title="Repeat (R)" aria-label="Repeat" @click="command('repeat')">
        <svg viewBox="0 0 20 20"><path d="M15.5 10a5.5 5.5 0 1 1-1.8-4.1M15.5 3.5v3h-3" /></svg>
      </button>
      <button type="button" class="icon sm" title="Next (Space)" aria-label="Next" @click="command('next')">
        <svg viewBox="0 0 20 20"><path d="m8 5 5 5-5 5" /></svg>
      </button>
    </nav>

    <Transition name="fade">
      <p v-if="soundPaused && !stepToast" key="sound" class="hint">{{ pausedHint }}</p>
      <p v-else-if="micProblem && !stepToast" key="mic" class="hint">{{ micProblem }}</p>
      <p v-else-if="demoRun && !stepToast" key="demo" class="hint">Demo run on a virtual cube</p>
      <p v-else-if="glassesHint && !stepToast" key="glasses" class="hint">Glasses not connected</p>
    </Transition>
    <MoveContext v-if="phase === 'solving'" ref="whyEl" v-model:open="whyOpen" class="why-pos" :ctx="moveCtx" />
    <VisionFeed v-if="wide && gateDone" ref="feedEl" v-model:open="showCamera" class="feed-pos" />
    <Transition name="drawer">
      <ConversationDrawer v-if="showHistory" @close="showHistory = false" />
    </Transition>
    <ConfettiBurst ref="confetti" />
    <SettingsModal v-model:open="settingsOpen" />

    <Transition name="gate">
      <div v-if="!gateDone || needToken" class="gate">
        <div class="gate-inner">
          <span class="mark big" aria-hidden="true"><i /><i /><i /><i /></span>
          <h1>CubeVision</h1>
          <form v-if="needToken" class="token" novalidate @submit.prevent="submitToken">
            <label for="cv-token" class="token-label">Access token</label>
            <p id="cv-token-help" class="token-help">This server is protected. Enter the access token you were given.</p>
            <div class="token-row">
              <input
                id="cv-token" ref="tokenInput" v-model="tokenDraft" type="password" name="cv-token"
                autocomplete="off" autocapitalize="off" spellcheck="false"
                :aria-invalid="tokenError ? 'true' : undefined"
                :aria-describedby="tokenError ? 'cv-token-help cv-token-error' : 'cv-token-help'"
                @input="tokenError = ''"
              >
              <button type="submit" class="start" :disabled="!tokenDraft.trim() || tokenBusy">{{ tokenBusy ? 'Checking…' : 'Continue' }}</button>
            </div>
            <p id="cv-token-error" class="token-error" role="alert">{{ tokenError }}</p>
          </form>
          <template v-else>
            <p>Your cube coach. Sound on.</p>
            <button type="button" class="start" :class="{ waiting: auth === 'checking' }" :disabled="auth !== 'ok'" @click="start">Start</button>
          </template>
        </div>
      </div>
    </Transition>
  </main>
</template>

<style scoped>
.app {
  position: fixed; inset: 0; overflow: hidden;
  background:
    radial-gradient(ellipse 60% 55% at 50% 42%, #17171a 0%, rgba(23, 23, 26, 0) 70%),
    var(--bg);
}
/* ------------------------------------------------ top */
.top {
  position: absolute; top: 0; left: 0; right: 0; z-index: 10;
  display: grid; grid-template-columns: 1fr auto 1fr; align-items: start; gap: 24px;
  padding: calc(var(--pad) - 4px) var(--pad) 0;
  padding-top: max(calc(var(--pad) - 4px), env(safe-area-inset-top));
}
.brand { display: flex; align-items: center; gap: 9px; min-width: 0; height: 32px; }
.word { font-family: var(--font-display); font-weight: 600; font-size: 14px; letter-spacing: -0.01em; }
.hint {
  position: absolute; left: var(--pad); bottom: calc(var(--pad) + 10px); z-index: 6; margin: 0;
  font-size: 12.5px; color: var(--text-3); display: flex; align-items: center; gap: 8px;
}
.hint::before { content: ""; width: 6px; height: 6px; border-radius: 50%; border: 1.5px solid currentColor; }
.fade-enter-active, .fade-leave-active { transition: opacity 0.4s; }
.fade-enter-from, .fade-leave-to { opacity: 0; }
.mark { flex-shrink: 0; display: grid; grid-template-columns: 1fr 1fr; gap: 1.5px; width: 13px; height: 13px; }
.mark i { border-radius: 1.5px; background: var(--text); }
.mark i:nth-child(2) { background: #ffd21f; }
.mark i:nth-child(3) { background: #14b350; }
.mark i:nth-child(4) { background: #d8232a; }
.rail { margin-top: 11px; width: min(520px, 44vw); }
.right { display: flex; align-items: center; justify-content: flex-end; gap: 14px; position: relative; height: 32px; }
.status { list-style: none; margin: 0; padding: 0; display: flex; gap: 10px; }
.status li { width: 16px; height: 16px; color: var(--text-3); opacity: 0.55; transition: color 0.3s, opacity 0.3s; }
.status li.on { color: var(--text-2); opacity: 1; }
.status li.alarm { color: var(--error); opacity: 1; }
.status li:first-child.on { color: var(--ok); }
.status svg { width: 16px; height: 16px; fill: none; stroke: currentColor; stroke-width: 1.3; stroke-linecap: round; stroke-linejoin: round; }
.status li:first-child svg circle { fill: currentColor; stroke: none; }
.icon {
  width: 32px; height: 32px; border-radius: 9px; border: 1px solid transparent; background: transparent;
  display: grid; place-items: center; color: var(--text-2);
  transition: background-color 0.2s, color 0.2s, border-color 0.2s;
}
.icon:hover, .icon.open { color: var(--text); background: rgba(255, 255, 255, 0.06); }
.stop {
  height: 28px; padding: 0 12px; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.14); background: transparent;
  color: var(--text-2); font: inherit; font-size: 12px; font-weight: 500; letter-spacing: 0.01em;
  transition: background-color 0.2s, color 0.2s, border-color 0.2s;
}
.stop:hover { color: var(--text); background: rgba(255, 255, 255, 0.06); border-color: rgba(255, 255, 255, 0.24); }
.icon svg { width: 20px; height: 20px; fill: none; stroke: currentColor; stroke-width: 1.5; stroke-linecap: round; stroke-linejoin: round; }
.status-btn {
  display: flex; align-items: center; height: 32px; padding: 0 8px; margin: 0 -8px 0 0;
  border: 0; border-radius: 9px; background: transparent; cursor: pointer;
  transition: background-color 0.2s;
}
.status-btn:hover, .status-btn[aria-expanded="true"] { background: rgba(255, 255, 255, 0.06); }
.status-list {
  position: absolute; top: 42px; right: 46px; z-index: 20; margin: 0; padding: 10px 14px;
  list-style: none; display: grid; gap: 8px; white-space: nowrap;
  background: #161618; border: 1px solid var(--header-border); border-radius: 12px;
  font-size: 13px; color: var(--text-2);
}
.status-list li { display: flex; align-items: center; gap: 9px; }
.status-list i { width: 7px; height: 7px; border-radius: 50%; background: var(--text-3); opacity: 0.6; }
.status-list li.on i { background: var(--ok); opacity: 1; }
.status-list li.alarm { color: var(--error); }
.status-list li.alarm i { background: var(--error); opacity: 1; }

/* ------------------------------------------------ bottom */
.bottom {
  position: absolute; left: 0; right: 0; bottom: 0; z-index: 5;
  padding: 0 var(--pad) calc(var(--pad) + 8px);
  padding-bottom: max(calc(var(--pad) + 8px), env(safe-area-inset-bottom));
  pointer-events: none;
}
.bottom > * { pointer-events: auto; }
/* keep the caption clear of the move controls (bottom right) and the hint (bottom left) */
@media (min-width: 641px) { .bottom:not(:has(.solved-wrap)) { padding-left: calc(var(--pad) + 150px); padding-right: calc(var(--pad) + 150px); } }
.solved-wrap { display: flex; justify-content: center; }
@media (min-width: 760px) {
  .solved .bottom { top: 0; display: flex; align-items: center; justify-content: flex-end; padding-right: calc(var(--pad) + 3vw); padding-top: 84px; }
  .solved-wrap { max-height: 100%; overflow: auto; }
  .solved-wrap { width: min(460px, 56vw); }
}
.controls {
  position: absolute; right: var(--pad); bottom: calc(var(--pad) + 4px); z-index: 6;
  display: flex; gap: 2px; padding: 3px; border-radius: 12px;
  border: 1px solid var(--line);
}
.icon.sm { width: 30px; height: 30px; border-radius: 8px; }
.icon.sm svg { width: 18px; height: 18px; }
.why-pos { position: absolute; left: var(--pad); top: calc(var(--pad) + 92px); z-index: 6; }
.feed-pos { position: absolute; right: var(--pad); top: calc(var(--pad) + 92px); z-index: 6; }
.solved .feed-pos { display: none; } /* the solved card uses the right side */
@media (max-width: 760px) { .why-pos { left: var(--pad); right: var(--pad); top: calc(var(--pad) + 126px); width: auto; } }

/* ------------------------------------------------ step toast */
.toast {
  position: absolute; left: 0; right: 0; top: calc(var(--pad) + 62px); z-index: 4; pointer-events: none;
  display: flex; flex-direction: column; align-items: center; gap: 12px;
}
.toast-label {
  font-family: var(--font-display); font-weight: 600; font-size: clamp(22px, 2.6vw, 32px); letter-spacing: -0.015em;
  text-shadow: 0 2px 30px rgba(0, 0, 0, 0.6);
}
.toast-line { width: 56px; height: 2px; border-radius: 1px; background: var(--ok); animation: grow 1.6s var(--ease-out) both; transform-origin: center; }
@keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
.toast-enter-active { transition: opacity 0.35s var(--ease-out), transform 0.5s var(--ease-out); }
.toast-leave-active { transition: opacity 0.4s ease-in, transform 0.4s ease-in; }
.toast-enter-from { opacity: 0; transform: translateY(10px) scale(0.98); }
.toast-leave-to { opacity: 0; transform: translateY(-6px); }

/* ------------------------------------------------ gate */
.gate {
  position: absolute; inset: 0; z-index: 50; display: grid; place-items: center;
  background: rgba(10, 10, 11, 0.8);
}
.gate-inner { display: flex; flex-direction: column; align-items: center; text-align: center; padding: var(--pad); }
.mark.big { width: 26px; height: 26px; gap: 3px; margin-bottom: 18px; }
.mark.big i { border-radius: 3px; }
.gate h1 { margin: 0; font-family: var(--font-display); font-weight: 600; font-size: 34px; letter-spacing: -0.025em; }
.gate p { margin: 8px 0 28px; color: var(--text-2); font-size: 15px; }
.start {
  height: 46px; min-width: 160px; padding: 0 28px; border: 0; border-radius: 23px;
  background: var(--text); color: var(--bg); font-weight: 600; font-size: 15px;
  transition: transform 0.15s var(--ease-out), background-color 0.2s;
}
.start:hover:not(:disabled) { background: #fff; }
.start:active:not(:disabled) { transform: scale(0.97); }
.start:disabled { opacity: 0.45; cursor: default; }
.start.waiting { opacity: 0; } /* asking the server whether it needs a token (a split second) */
.token { display: flex; flex-direction: column; align-items: stretch; width: min(380px, 100%); margin-top: 22px; text-align: left; }
.token-label { font-size: 13.5px; font-weight: 500; color: var(--text); }
.gate .token-help { margin: 3px 0 12px; font-size: 12.5px; line-height: 1.4; color: var(--text-3); }
.token-row { display: flex; gap: 8px; }
.token-row input {
  flex: 1; min-width: 0; height: 46px; padding: 0 16px; border-radius: 23px;
  border: 1px solid var(--line-strong); background: #0e0e10; font-size: 15px;
  transition: border-color 0.2s;
}
.token-row input:focus-visible { outline: none; border-color: rgba(243, 242, 238, 0.7); }
.token-row input[aria-invalid="true"] { border-color: var(--error); }
.token-row .start { min-width: 0; padding: 0 22px; }
.gate .token-error { min-height: 1.4em; margin: 8px 0 0 16px; font-size: 12.5px; color: var(--error); }
.gate-leave-active { transition: opacity 0.5s var(--ease-out); }
.gate-leave-to { opacity: 0; }

/* ------------------------------------------------ transitions */
.swap-enter-active { transition: opacity 0.5s var(--ease-out), transform 0.6s var(--ease-out); transition-delay: 1.6s; }
.swap-leave-active { transition: opacity 0.2s; }
.swap-enter-from { opacity: 0; transform: translateY(16px); }
.swap-leave-to { opacity: 0; }
.drawer-enter-active, .drawer-leave-active { transition: transform 0.3s var(--ease-out); }
.drawer-enter-from, .drawer-leave-to { transform: translateX(100%); }

/* ------------------------------------------------ narrow */
@media (max-width: 760px) {
  .top { grid-template-columns: 1fr auto; row-gap: 14px; }
  .toast { top: calc(var(--pad) + 104px); }
  .rail { grid-column: 1 / -1; grid-row: 2; width: 100%; margin-top: 0; }
  .hint { left: 0; right: 0; bottom: auto; top: calc(var(--pad) + 96px); justify-content: center; font-size: 12px; }
}
@media (max-width: 640px) {
  /* phones: Back / Repeat / Next centred under the instruction, with touch-sized buttons */
  .controls { left: 50%; right: auto; transform: translateX(-50%); bottom: max(var(--pad), env(safe-area-inset-bottom)); gap: 6px; }
  .controls .icon { width: 52px; height: 40px; }
  .app.solving .bottom { padding-bottom: calc(max(var(--pad), env(safe-area-inset-bottom)) + 60px); }
  .status { gap: 8px; }
  .status li, .status svg { width: 14px; height: 14px; }
}
</style>
