<script setup lang="ts">
// Optional "why am I doing this?" panel, left of the cube while solving. Collapsed to a small
// pill by default; the open/closed choice is remembered in this browser.
import type { MoveContext } from '~/utils/explain'

const props = defineProps<{ ctx: MoveContext | null }>()
const open = defineModel<boolean>('open', { default: false })

const KEY = 'cv-why-open'
onMounted(() => {
  try { open.value = localStorage.getItem(KEY) === '1' } catch { /* private mode: stay closed */ }
})
watch(open, (v) => { try { localStorage.setItem(KEY, v ? '1' : '0') } catch { /* ignore */ } })
const showMore = ref(false)
watch(() => props.ctx?.stage, () => { showMore.value = false })
</script>

<template>
  <aside v-if="ctx" class="why" :class="{ open }" aria-label="Why this move">
    <button type="button" class="head" :aria-expanded="open" @click="open = !open">
      <span class="q" aria-hidden="true">?</span>
      <span class="title">{{ open ? ctx.stage : 'Why this move?' }}</span>
      <svg class="chev" viewBox="0 0 16 16" aria-hidden="true"><path d="m6 4 4 4-4 4" /></svg>
    </button>
    <div v-if="open" class="body">
      <p class="step">{{ ctx.why }}</p>
      <Transition name="note" mode="out-in">
        <div v-if="ctx.move" :key="ctx.key" class="note">
          <span class="label">{{ ctx.move.label }}</span>
          <p>{{ ctx.move.text }}</p>
        </div>
      </Transition>
      <template v-if="ctx.more">
        <button type="button" class="more-btn" :aria-expanded="showMore" @click="showMore = !showMore">
          {{ showMore ? 'Less' : 'Going further' }}
        </button>
        <p v-if="showMore" class="more">{{ ctx.more }}</p>
      </template>
    </div>
  </aside>
</template>

<style scoped>
.why {
  width: clamp(240px, 24vw, 320px); box-sizing: border-box;
  border: 1px solid var(--header-border); border-radius: 14px;
  background: rgba(22, 22, 24, 0.82);
  -webkit-backdrop-filter: blur(16px); backdrop-filter: blur(16px);
  transition: width 0.25s var(--ease-out);
}
.why:not(.open) { width: auto; }
.head {
  display: flex; align-items: center; gap: 10px; width: 100%;
  padding: 10px 12px; border: 0; background: none; cursor: pointer;
  font: inherit; color: var(--text); text-align: left;
}
.q {
  flex: none; width: 20px; height: 20px; border-radius: 50%; display: grid; place-items: center;
  font-size: 12px; font-weight: 600; color: var(--bg); background: var(--text-2);
}
.title { flex: 1; font-size: 13.5px; font-weight: 500; }
.chev { width: 14px; height: 14px; fill: none; stroke: var(--text-3); stroke-width: 1.6; stroke-linecap: round; transition: transform 0.2s; }
.open .chev { transform: rotate(90deg); }
.body { padding: 0 14px 14px; max-height: min(60vh, 460px); overflow: auto; }
.step { margin: 0; font-size: 13.5px; line-height: 1.5; color: var(--text-2); }
.note {
  margin-top: 12px; padding: 10px 12px; border-radius: 10px;
  background: rgba(255, 255, 255, 0.05);
}
.label { display: block; font-size: 12px; font-weight: 600; color: var(--text); margin-bottom: 4px; font-family: var(--font-display); }
.note p { margin: 0; font-size: 13px; line-height: 1.5; color: var(--text-2); }
.more-btn {
  margin-top: 10px; padding: 0; border: 0; background: none; cursor: pointer;
  font: inherit; font-size: 12.5px; color: var(--link, #2997ff);
}
.more { margin: 6px 0 0; font-size: 12.5px; line-height: 1.5; color: var(--text-3); }
.note-enter-active { transition: opacity 0.3s, transform 0.3s var(--ease-out); }
.note-leave-active { transition: opacity 0.12s; }
.note-enter-from { opacity: 0; transform: translateY(4px); }
.note-leave-to { opacity: 0; }
@media (max-width: 760px) {
  .why, .why:not(.open) { width: auto; } /* the page pins left and right edges */
  .body { max-height: 38vh; }
}
</style>
