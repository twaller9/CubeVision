<script setup lang="ts">
// The cube as the backend currently sees it: stickers fill in as the vision model reads
// them, it spins when the scan is complete, and layers turn as the user follows the coach.
const { snapshot, simulate } = useCube()

const root = ref<HTMLElement>()
const status = ref<CubeStatus>({ label: 'Connecting…', done: false, count: '', progress: 0, face: null })
const running = ref(false)
let cube: LiveCube | undefined
let timer: ReturnType<typeof setInterval> | undefined

onMounted(() => {
  cube = createLiveCube(root.value!, (s) => { status.value = s })
  if (snapshot.value) cube.setSnapshot(snapshot.value)
})
onBeforeUnmount(() => { stopMoves(); cube?.dispose() })
watch(snapshot, (s) => { if (s) cube?.setSnapshot(s) })

const phase = computed(() => snapshot.value?.phase as string | undefined)
const canSolve = computed(() => phase.value === 'solving')

function stopMoves() {
  clearInterval(timer)
  timer = undefined
  running.value = false
}
async function scan() {
  stopMoves()
  await simulate('live_scan')
}
function toggleMoves() {
  if (running.value) return stopMoves()
  running.value = true
  timer = setInterval(async () => {
    if (phase.value !== 'solving') return stopMoves()
    await simulate('next_move')
  }, 380)
}
</script>

<template>
  <div class="live">
    <div ref="root" class="stage" role="img" :aria-label="`Cube: ${status.label} ${status.count}`" />
    <div class="top">
      <span class="badge" :class="{ done: status.done }">{{ status.label }}</span>
      <Transition name="fade">
        <span v-if="status.face" class="badge face">{{ status.face }}</span>
      </Transition>
    </div>
    <div class="bottom">
      <div class="meter">
        <span class="count">{{ status.count }}</span>
        <div class="bar"><div :class="{ full: status.progress >= 1 }" :style="{ width: `${status.progress * 100}%` }" /></div>
      </div>
      <div class="actions">
        <button type="button" @click="scan">Demo scan</button>
        <button type="button" :disabled="!canSolve" :class="{ on: running }" @click="toggleMoves">
          {{ running ? 'Pause' : 'Do all moves' }}
        </button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.live { position: absolute; inset: 0; }
.stage { position: absolute; inset: 0; }
.top, .bottom {
  position: absolute; left: 0; right: 0; padding: 14px 16px;
  display: flex; gap: 8px; pointer-events: none;
}
.top { top: 0; flex-wrap: wrap; }
.bottom { bottom: 0; align-items: flex-end; justify-content: space-between; }
.badge {
  font-size: 12px; font-weight: 500; padding: 4px 10px; border-radius: 999px;
  background: rgba(255, 255, 255, 0.08); color: var(--text);
  -webkit-backdrop-filter: blur(12px); backdrop-filter: blur(12px);
}
.badge.done { background: rgba(48, 209, 88, 0.18); color: #30D158; }
.badge.face { color: var(--link); }
.meter { display: flex; flex-direction: column; gap: 6px; min-width: 0; flex: 0 1 180px; }
.count { font-size: 12px; color: #A1A1A6; font-variant-numeric: tabular-nums; }
.bar { height: 4px; border-radius: 2px; background: rgba(255, 255, 255, 0.1); overflow: hidden; }
.bar > div { height: 100%; background: var(--link); transition: width 0.3s ease, background 0.3s; }
.bar > div.full { background: #30D158; }
.actions { display: flex; gap: 8px; pointer-events: auto; flex-wrap: wrap; justify-content: flex-end; }
button {
  font: inherit; font-size: 12px; font-weight: 500; color: var(--text);
  background: rgba(255, 255, 255, 0.08); border: 1px solid var(--header-border);
  border-radius: 999px; padding: 5px 12px; cursor: pointer;
}
button:hover:not(:disabled) { background: rgba(255, 255, 255, 0.14); }
button:disabled { opacity: 0.4; cursor: default; }
button.on { border-color: var(--link); color: var(--link); }
.fade-enter-active, .fade-leave-active { transition: opacity 0.2s; }
.fade-enter-from, .fade-leave-to { opacity: 0; }
</style>
