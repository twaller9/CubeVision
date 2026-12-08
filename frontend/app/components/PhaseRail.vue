<script setup lang="ts">
// Scan · Cross · F2L · Top face · Finish, derived from snapshot.steps[].phase/status.
// Each segment fills with progress; segments with several steps (the four F2L pairs) get ticks.
import type { Snapshot } from '~/utils/protocol'

const props = defineProps<{ snap: Snapshot | null }>()

// While re-scanning mid-solve (cube dropped, "scan it again") the snapshot has no steps; keep
// showing how far the solve got (FE-B4). A reset, or a rescan after a finished solve, clears it.
const held = ref<{ steps: NonNullable<Snapshot['steps']>, move_index: number } | null>(null)
const { snapshot: prevSnap, onBatch } = useSession()
onBatch(({ events, snapshot }) => {
  for (const ev of events) {
    if (ev.type === 'reset') held.value = null
    else if (ev.type === 'lost') {
      const p = prevSnap.value // listeners run before the new snapshot is published
      if (p?.phase === 'solving' && p.steps?.length) held.value = { steps: p.steps, move_index: p.move_index ?? 0 }
      else if (p?.phase !== 'scanning') held.value = null // a new cube after a finished solve
    }
  }
  if (snapshot?.steps?.length) held.value = null
})

const GROUPS = [
  { key: 'scan', label: 'Scan', phases: [] as string[] },
  { key: 'cross', label: 'Cross', phases: ['cross'] },
  { key: 'f2l', label: 'F2L', phases: ['f2l'] },
  { key: 'oll', label: 'Top face', phases: ['oll'] },
  { key: 'finish', label: 'Finish', phases: ['pll', 'auf'] },
]

const segments = computed(() => {
  const s = props.snap
  const phase = s?.phase ?? 'scanning'
  const keep = phase === 'scanning' && !s?.steps?.length ? held.value : null
  const steps = keep?.steps ?? s?.steps ?? []
  const moveIndex = keep?.move_index ?? s?.move_index ?? 0
  let at = 0
  const starts = steps.map((st) => { const a = at; at += st.moves.length; return a })
  return GROUPS.map((g) => {
    if (g.key === 'scan') {
      const known = s?.stickers_known ?? 0
      return { ...g, state: phase === 'scanning' ? 'current' : 'done', fill: phase === 'scanning' ? known / 54 : 1, ticks: [] as number[], count: phase === 'scanning' ? known : null }
    }
    const idx = steps.map((st, i) => (g.phases.includes(st.phase) ? i : -1)).filter(i => i >= 0)
    if (!idx.length || (phase === 'scanning' && !keep)) return { ...g, state: phase === 'solved' ? 'done' : 'todo', fill: phase === 'solved' ? 1 : 0, ticks: [], count: null }
    const total = idx.reduce((a, i) => a + Math.max(1, steps[i]!.moves.length), 0)
    let done = 0
    for (const i of idx) {
      const st = steps[i]!, len = Math.max(1, st.moves.length)
      if (st.status === 'done') done += len
      else if (st.status === 'current') done += Math.min(len, Math.max(0, moveIndex - starts[i]!))
    }
    const state = phase === 'solved' || idx.every(i => steps[i]!.status === 'done')
      ? 'done'
      : !keep && idx.some(i => steps[i]!.status === 'current') ? 'current' : 'todo' // re-scanning: Scan is current
    // tick marks at step boundaries inside the segment
    const ticks: number[] = []
    let acc = 0
    for (const i of idx.slice(0, -1)) { acc += Math.max(1, steps[i]!.moves.length); ticks.push(acc / total) }
    return { ...g, state, fill: state === 'done' ? 1 : done / total, ticks, count: null }
  })
})
</script>

<template>
  <ol class="rail" aria-label="Progress">
    <li v-for="seg in segments" :key="seg.key" :class="seg.state" :aria-current="seg.state === 'current' ? 'step' : undefined">
      <div class="track">
        <div class="fill" :style="{ transform: `scaleX(${seg.fill})` }" />
        <span v-for="(t, i) in seg.ticks" :key="i" class="tick" :style="{ left: `${t * 100}%` }" />
      </div>
      <span class="label">
        {{ seg.label }}<span v-if="seg.count !== null" class="count">{{ seg.count }}/54</span>
      </span>
    </li>
  </ol>
</template>

<style scoped>
.rail {
  list-style: none; margin: 0; padding: 0;
  display: grid; grid-template-columns: 0.8fr 0.8fr 1.6fr 1fr 1fr; gap: 6px;
  width: min(520px, 100%);
}
li { display: flex; flex-direction: column; gap: 9px; min-width: 0; }
.track {
  position: relative; height: 3px; border-radius: 2px; overflow: hidden;
  background: rgba(255, 255, 255, 0.1);
}
.fill {
  position: absolute; inset: 0; transform-origin: left center;
  background: var(--text-2);
  transition: transform 0.6s var(--ease-out), background-color 0.4s;
}
.current .fill { background: var(--text); }
.done .fill { background: rgba(243, 242, 238, 0.42); }
.tick { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px; background: var(--bg); }
.label {
  font-size: 11.5px; font-weight: 500; color: var(--text-3); white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; transition: color 0.3s;
  display: flex; gap: 6px; align-items: baseline;
}
.current .label { color: var(--text); }
.done .label { color: var(--text-2); }
.count { font-variant-numeric: tabular-nums; color: var(--text-3); font-weight: 400; }
@media (max-width: 480px) {
  .label { font-size: 10.5px; }
  .count { display: none; }
}
</style>
