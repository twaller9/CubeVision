<script setup lang="ts">
// Camera debug feed (GET /api/vision/debug.jpg, 204 = no frame yet), polled ~2/s while shown.
// Fetched (not an <img src>), so the access token goes in the Authorization header.
defineEmits<{ close: [] }>()
const { apiFetch, mock, snapshot } = useSession()
// the server keeps serving the last processed frame after the glasses stop streaming (FE-B3)
const cameraLive = computed(() => !!snapshot.value?.clients?.camera)
const src = ref<string | null>(null)
const empty = ref(false)
let timer: ReturnType<typeof setTimeout> | undefined
let alive = true

async function poll() {
  if (!alive) return
  if (!mock.value && !document.hidden) {
    try {
      const r = await apiFetch('/api/vision/debug.jpg', { cache: 'no-store' })
      if (r.status === 200) {
        const url = URL.createObjectURL(await r.blob())
        if (src.value) URL.revokeObjectURL(src.value)
        src.value = url
        empty.value = false
      } else empty.value = true
    } catch { empty.value = true }
  } else empty.value = true
  timer = setTimeout(poll, 500)
}
onMounted(poll)
onBeforeUnmount(() => { alive = false; clearTimeout(timer); if (src.value) URL.revokeObjectURL(src.value) })
</script>

<template>
  <figure class="pip">
    <img v-if="src && !empty && cameraLive" :src="src" alt="Camera debug view">
    <figcaption v-else>No camera frame</figcaption>
    <button type="button" class="x" aria-label="Hide camera feed" @click="$emit('close')">
      <svg viewBox="0 0 16 16" width="12" height="12"><path d="M4 4l8 8M12 4l-8 8" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" /></svg>
    </button>
  </figure>
</template>

<style scoped>
.pip {
  margin: 0; position: relative; width: 240px; aspect-ratio: 4 / 3; border-radius: 12px; overflow: hidden;
  background: #111113; border: 1px solid var(--line); display: grid; place-items: center;
}
img { width: 100%; height: 100%; object-fit: cover; display: block; }
figcaption { font-size: 12px; color: var(--text-3); }
.x {
  position: absolute; top: 6px; right: 6px; width: 24px; height: 24px; border-radius: 50%;
  border: 0; background: rgba(0, 0, 0, 0.55); color: var(--text); display: grid; place-items: center;
}
@media (max-width: 640px) { .pip { width: 150px; } }
</style>
