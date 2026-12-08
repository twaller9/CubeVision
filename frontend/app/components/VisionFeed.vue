<script setup lang="ts">
// "Live vision" panel, right of the cube: each frame the vision model analyses, with its
// detections drawn on (GET /api/vision/debug.jpg, 204 = no frame yet; polled only while open,
// fetched so the access token goes in the Authorization header), shown whole at its own shape
// (the glasses send portrait frames). Nothing else: no text under the picture.
const open = defineModel<boolean>('open', { default: false })
const { apiFetch, mock, snapshot } = useSession()

const cameraLive = computed(() => !!snapshot.value?.clients?.camera)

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

onBeforeUnmount(() => {
  alive = false
  clearTimeout(frameTimer)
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
      <figure class="frame" :class="{ has: src && cameraLive }">
        <img v-if="src && cameraLive" :src="src" alt="Latest camera frame, with what the vision model found drawn on it">
        <figcaption v-else>{{ mock ? 'No camera in demo mode' : 'Waiting for the camera…' }}</figcaption>
      </figure>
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
/* the whole frame at its own shape (portrait from the glasses), never cropped; capped in height */
.frame.has { aspect-ratio: auto; background: none; }
img { display: block; max-width: 100%; max-height: min(64vh, 560px); width: auto; height: auto; object-fit: contain; border-radius: 10px; }
figcaption { font-size: 12.5px; color: var(--text-3); }
@media (prefers-reduced-motion: reduce) { .dot.on { animation: none; } }
</style>
