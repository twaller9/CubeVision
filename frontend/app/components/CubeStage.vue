<script setup lang="ts">
// Owns the three.js cube and turns server batches into animation:
// solution -> whole-cube reorientation, progress / off_track -> layer turns, step_done ->
// highlight, snapshot.next -> looping move demo. Every batch ends in a reconcile to
// snapshot.display_state, so missed events never leave the cube wrong.
import type { LiveCube } from '~/utils/createLiveCube'
import type { Snapshot } from '~/utils/protocol'

const stateOf = (s: Snapshot) => (typeof s.display_state === 'string' && s.display_state.length === 54 ? s.display_state : '?'.repeat(54))

type Insets = { top: number, right: number, bottom: number, left: number }
const props = defineProps<{ frame?: Insets }>()
const emit = defineEmits<{ stepDone: [label: string] }>()
const { snapshot, onBatch } = useSession()
const el = ref<HTMLElement>()
let cube: LiveCube | null = null

onMounted(() => {
  cube = createLiveCube(el.value!)
  if (props.frame) cube.setFrame(props.frame)
  const s = snapshot.value
  if (s) {
    cube.reset(stateOf(s))
    cube.setMode(s.phase)
    cube.setPreview(s.next?.move ?? null, s.next?.kind)
  }
})
onBeforeUnmount(() => { cube?.dispose(); cube = null })
watch(() => props.frame, (v) => { if (v) cube?.setFrame(v) }, { deep: true })

onBatch(({ events, snapshot: snap, fresh }) => {
  if (!cube) return
  if (fresh && snap) {
    cube.reset(stateOf(snap))
    cube.setMode(snap.phase)
    cube.setPreview(snap.next?.move ?? null, snap.next?.kind)
    return
  }
  let reoriented = false
  for (const ev of events) {
    switch (ev.type) {
      case 'solution':
        if (snap && snap.phase !== 'scanning') {
          cube.setPreview(null)
          cube.reorient(ev.orientation?.rotation_from_scan ?? '', stateOf(snap))
          reoriented = true
        }
        break
      case 'progress':
        if (ev.moves_done?.length) cube.turns(ev.moves_done)
        break
      case 'off_track':
        cube.setPreview(null)
        if (ev.detected_moves?.length) cube.turns(ev.detected_moves, { error: true })
        break
      case 'step_done':
        if (events.some(e => e.type === 'solved')) break // the solved moment is cube + confetti only
        cube.highlight(ev.stickers ?? [])
        cube.then(() => emit('stepDone', ev.label || ev.title))
        break
      case 'lost':
      case 'reset':
        cube.setPreview(null)
        break
    }
  }
  if (!snap) return
  cube.sync(stateOf(snap), { reveal: snap.phase === 'scanning' || !reoriented })
  cube.then(() => cube?.setMode(snap.phase))
  cube.setPreview(snap.phase === 'solving' ? snap.next?.move ?? null : null, snap.next?.kind)
})
</script>

<template>
  <div ref="el" class="stage" role="img" aria-label="Your cube" />
</template>

<style scoped>
.stage { position: absolute; inset: 0; }
</style>
