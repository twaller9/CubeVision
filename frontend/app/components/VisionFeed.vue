<script setup lang="ts">
// "Live vision" panel, right of the cube. Top: each frame the vision model analyses, with its
// detections drawn on (GET /api/vision/debug.jpg, 204 = no frame yet; polled only while open,
// fetched so the access token goes in the Authorization header). Below it, what the vision side
// is doing, paced so it can be read even though frames arrive ~5x a second:
//   - numbers (stickers in view, frames/s): refreshed once a second
//   - "what I see" and "least sure" sentences: held until they've had time to be read
//   - the scan-certainty grid: live (it's a picture)
//   - moments: newest on top, 3 kept, each fading after ~8 s
// Data: snapshot.vision (backend/cubevision/vision_view.py) and snapshot.frames.
import type { Snapshot } from '~/utils/protocol'

const open = defineModel<boolean>('open', { default: false })
const { apiFetch, mock, snapshot, onBatch } = useSession()

const NAMES: Record<string, string> = { W: 'white', Y: 'yellow', R: 'red', O: 'orange', G: 'green', B: 'blue' }
const SWATCH: Record<string, string> = { W: '#f2f1ea', Y: '#ffd21f', R: '#d8232a', O: '#ff7417', G: '#14b350', B: '#1565d8' }
const SIDE_ORDER = ['W', 'Y', 'G', 'B', 'R', 'O']
const name = (c?: string | null) => (c && NAMES[c]) || 'unknown'

const cameraLive = computed(() => !!snapshot.value?.clients?.camera)
const phase = computed(() => snapshot.value?.phase)

// ---------------------------------------------------------------- frame image
const src = ref<string | null>(null)
let frameTimer: ReturnType<typeof setTimeout> | undefined
let alive = true
async function pollFrame() {
  if (!alive || !open.value) return
  if (!mock.value && !document.hidden && cameraLive.value) {
    try {
      const r = await apiFetch('/api/vision/debug.jpg', { cache: 'no-store' })
      if (r.status === 200) {
        const url = URL.createObjectURL(await r.blob())
        if (src.value) URL.revokeObjectURL(src.value)
        src.value = url
      }
    } catch { /* keep the last frame */ }
  }
  frameTimer = setTimeout(pollFrame, 250)
}
watch(open, (v) => { if (v) { clearTimeout(frameTimer); pollFrame() } })
onMounted(() => { if (open.value) pollFrame() })

// ---------------------------------------------------------------- numbers, once a second
const numbers = ref('')
function refreshNumbers() {
  const s = snapshot.value
  const last = s?.vision?.last
  const fps = s?.frames?.processed_fps
  const parts: string[] = []
  if (last) parts.push(`${last.stickers} sticker${last.stickers === 1 ? '' : 's'} in view`)
  if (cameraLive.value && fps !== undefined) parts.push(`${Math.round(fps)} frames/s analysed`)
  numbers.value = parts.join(' · ')
}
const numbersTimer = setInterval(refreshNumbers, 1000)

// ---------------------------------------------------------------- sentences, paced for reading
const seeing = heldText()
const unsure = heldText()
const recent: { t: number, ls: NonNullable<NonNullable<Snapshot['vision']>['last']>['least_sure'] }[] = []

function describeSides(sides: string[]) {
  const named = [...new Set(sides)].map(name)
  if (!named.length) return 'I can\'t see the cube right now.'
  if (named.length === 1) return `I can see the ${named[0]} side.`
  return `I can see the ${named.slice(0, -1).join(', ')} and ${named.at(-1)} sides.`
}

function onFrame(s: Snapshot) {
  const last = s.vision?.last
  if (!last) return
  if (last.screen_rejected) seeing.set('That cube is on a screen, so I\'m ignoring it.')
  else seeing.set(describeSides(last.sides))
  // least-sure sticker: the worst one over the last ~2 s, so it doesn't flicker between stickers
  const now = Date.now()
  recent.push({ t: now, ls: last.least_sure })
  while (recent.length && now - recent[0]!.t > 2000) recent.shift()
  const worst = recent.map(r => r.ls).filter(Boolean).sort((a, b) => a!.p - b!.p)[0]
  if (!worst) { unsure.set(''); return }
  const pct = (p: number) => `${Math.round(p * 100)}%`
  if (worst.p >= 0.9) unsure.set('Every sticker in view reads clearly.')
  else if (worst.alt && worst.alt_p !== null) {
    unsure.set(`Least sure: a sticker on the ${name(worst.side)} side. ${pct(worst.p)} ${name(worst.colour)}, ${pct(worst.alt_p)} ${name(worst.alt)}.`)
  } else unsure.set(`Least sure: a ${name(worst.colour)} sticker on the ${name(worst.side)} side (${pct(worst.p)} sure).`)
}

// ---------------------------------------------------------------- certainty grid (scanning)
const certainty = computed(() => {
  const c = snapshot.value?.vision?.certainty
  if (!c || phase.value !== 'scanning') return null
  return SIDE_ORDER.map(col => ({ col, ...(c[col] ?? { views: 0, cells: [] as [string, number][] }) }))
})

// ---------------------------------------------------------------- moments
interface Moment { id: number, text: string }
const moments = ref<Moment[]>([])
let momentId = 0
const momentTimers = new Set<ReturnType<typeof setTimeout>>()
function moment(text: string) {
  if (moments.value[0]?.text === text) return
  const m = { id: ++momentId, text }
  moments.value = [m, ...moments.value].slice(0, 3)
  const t = setTimeout(() => { momentTimers.delete(t); moments.value = moments.value.filter(x => x.id !== m.id) }, 8000)
  momentTimers.add(t)
}
let sidesDone = new Set<string>()
let prevPhase: string | undefined
let prevMoveIndex: number | undefined
let prevNext: string | undefined
let lastScreenMoment = 0

onBatch(({ events, snapshot: s }) => {
  for (const ev of events) {
    if (ev.type === 'off_track') moment('That wasn\'t the planned move. I worked out what you did instead.')
    else if (ev.type === 'lost') moment('Lost track of the cube. I need another look.')
  }
  if (!s) return
  onFrame(s)
  // a side is "read" once every sticker on it is at least 90% sure
  const cert = s.vision?.certainty
  if (s.phase === 'scanning' && cert) {
    for (const [col, side] of Object.entries(cert)) {
      if (sidesDone.has(col) || side.cells.length !== 9 || !side.cells.every(([, p]) => p >= 0.9)) continue
      sidesDone.add(col)
      moment(`Read the whole ${name(col)} side (${side.views} look${side.views === 1 ? '' : 's'}).`)
    }
  }
  if (s.phase === 'scanning' && prevPhase && prevPhase !== 'scanning') sidesDone = new Set()
  if (prevPhase === 'scanning' && s.phase === 'solving') moment('Cube read: every sticker fits together into a real cube.')
  if (s.phase === 'solving' && prevMoveIndex !== undefined && s.move_index === prevMoveIndex + 1 && prevNext) {
    moment(`Spotted your turn: ${prevNext}.`)
  }
  if (s.vision?.last?.screen_rejected && Date.now() - lastScreenMoment > 20000) {
    lastScreenMoment = Date.now()
    moment('Ignored a cube on a screen. I only follow the real one.')
  }
  prevPhase = s.phase
  prevMoveIndex = s.move_index
  prevNext = s.next?.kind === 'plan' ? s.next.move : undefined
})

onBeforeUnmount(() => {
  alive = false
  clearTimeout(frameTimer)
  clearInterval(numbersTimer)
  seeing.dispose(); unsure.dispose()
  momentTimers.forEach(clearTimeout)
  if (src.value) URL.revokeObjectURL(src.value)
})
</script>

<template>
  <aside class="feed" :class="{ open }" aria-label="Live vision">
    <button type="button" class="head" :aria-expanded="open" @click="open = !open">
      <span class="dot" :class="{ on: cameraLive }" aria-hidden="true" />
      <span class="title">Live vision</span>
      <svg class="chev" viewBox="0 0 16 16" aria-hidden="true"><path d="m6 4 4 4-4 4" /></svg>
    </button>
    <div v-if="open" class="body">
      <figure class="frame">
        <img v-if="src && cameraLive" :src="src" alt="Latest camera frame, with what the vision model found drawn on it">
        <figcaption v-else>{{ mock ? 'No camera in demo mode' : 'Waiting for the camera…' }}</figcaption>
      </figure>
      <p v-if="numbers" class="numbers">{{ numbers }}</p>

      <div class="lines" aria-live="polite">
        <Transition name="line" mode="out-in">
          <p v-if="seeing.shown.value" :key="seeing.shown.value" class="line">{{ seeing.shown.value }}</p>
        </Transition>
        <Transition name="line" mode="out-in">
          <p v-if="unsure.shown.value" :key="unsure.shown.value" class="line sub">{{ unsure.shown.value }}</p>
        </Transition>
      </div>

      <div v-if="certainty" class="cert">
        <span class="label">How sure the scan is</span>
        <div class="sides">
          <div v-for="side in certainty" :key="side.col" class="side" :title="`${name(side.col)} side: ${side.views} look${side.views === 1 ? '' : 's'}`">
            <div class="g">
              <i
                v-for="(cell, i) in (side.cells.length ? side.cells : Array(9).fill(['?', 0]))" :key="i"
                :style="{ background: SWATCH[cell[0]] ?? 'transparent', opacity: cell[0] === '?' ? 1 : 0.25 + 0.75 * cell[1] }"
                :class="{ unk: cell[0] === '?' }"
              />
            </div>
            <span class="views">{{ side.views || '' }}</span>
          </div>
        </div>
        <span class="hint">Faint = not sure yet. Each look at a side adds evidence.</span>
      </div>

      <TransitionGroup v-if="moments.length" tag="ul" name="moment" class="moments">
        <li v-for="m in moments" :key="m.id">{{ m.text }}</li>
      </TransitionGroup>
    </div>
  </aside>
</template>

<style scoped>
.feed {
  width: clamp(240px, 24vw, 320px); box-sizing: border-box;
  border: 1px solid var(--header-border); border-radius: 14px;
  background: rgba(22, 22, 24, 0.82);
  -webkit-backdrop-filter: blur(16px); backdrop-filter: blur(16px);
}
.feed:not(.open) { width: auto; }
.head {
  display: flex; align-items: center; gap: 10px; width: 100%;
  padding: 10px 12px; border: 0; background: none; cursor: pointer;
  font: inherit; color: var(--text); text-align: left;
}
.dot { flex: none; width: 8px; height: 8px; border-radius: 50%; background: var(--text-3); margin: 0 6px 0 4px; }
.dot.on { background: var(--error, #ff3b30); box-shadow: 0 0 0 3px rgba(255, 59, 48, 0.22); animation: pulse 1.6s ease-in-out infinite; }
@keyframes pulse { 50% { box-shadow: 0 0 0 6px rgba(255, 59, 48, 0); } }
.title { flex: 1; font-size: 13.5px; font-weight: 500; }
.chev { width: 14px; height: 14px; fill: none; stroke: var(--text-3); stroke-width: 1.6; stroke-linecap: round; transition: transform 0.2s; }
.open .chev { transform: rotate(90deg); }
.body { padding: 0 12px 12px; max-height: calc(100vh - 220px); overflow: auto; }
.frame {
  margin: 0; aspect-ratio: 4 / 3; border-radius: 10px; overflow: hidden;
  background: #111113; display: grid; place-items: center;
}
img { width: 100%; height: 100%; object-fit: cover; display: block; }
figcaption { font-size: 12.5px; color: var(--text-3); }
.numbers { margin: 8px 2px 0; font-size: 12px; color: var(--text-3); font-variant-numeric: tabular-nums; }
.lines { margin-top: 10px; display: grid; gap: 6px; }
.line { margin: 0; font-size: 13.5px; line-height: 1.45; color: var(--text); }
.line.sub { font-size: 12.5px; color: var(--text-2); }
.cert { margin-top: 12px; display: grid; gap: 7px; }
.label { font-size: 12px; font-weight: 600; color: var(--text-2); }
.sides { display: grid; grid-template-columns: repeat(6, 1fr); gap: 6px; }
.side { display: grid; justify-items: center; gap: 3px; }
.g { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.5px; width: 100%; aspect-ratio: 1; }
.g i { border-radius: 2px; transition: background-color 0.3s, opacity 0.3s; }
.g i.unk { background: rgba(255, 255, 255, 0.07) !important; }
.views { font-size: 10.5px; color: var(--text-3); min-height: 13px; font-variant-numeric: tabular-nums; }
.hint { font-size: 11.5px; color: var(--text-3); }
.moments { list-style: none; margin: 12px 0 0; padding: 0; display: grid; gap: 6px; }
.moments li {
  font-size: 12.5px; line-height: 1.4; color: var(--text-2);
  padding: 7px 10px; border-radius: 9px; background: rgba(255, 255, 255, 0.05);
}
.moments li:first-child { color: var(--text); }
.line-enter-active { transition: opacity 0.35s, transform 0.35s var(--ease-out); }
.line-leave-active { transition: opacity 0.15s; }
.line-enter-from { opacity: 0; transform: translateY(4px); }
.line-leave-to { opacity: 0; }
.moment-enter-active { transition: opacity 0.35s, transform 0.35s var(--ease-out); }
.moment-leave-active { transition: opacity 0.8s; }
.moment-enter-from { opacity: 0; transform: translateY(-6px); }
.moment-leave-to { opacity: 0; }
.moment-move { transition: transform 0.35s var(--ease-out); }
@media (prefers-reduced-motion: reduce) { .dot.on { animation: none; } }
</style>
