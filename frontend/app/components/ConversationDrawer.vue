<script setup lang="ts">
defineEmits<{ close: [] }>()
const { conversation } = useSession()
const list = ref<HTMLElement>()
watch(() => conversation.value.length, async () => {
  await nextTick()
  list.value?.scrollTo({ top: list.value.scrollHeight, behavior: 'smooth' })
}, { immediate: true })
</script>

<template>
  <aside class="drawer" aria-label="Conversation">
    <header>
      <span>Conversation</span>
      <button type="button" class="x" aria-label="Close conversation" @click="$emit('close')">
        <svg viewBox="0 0 16 16" width="12" height="12"><path d="M4 4l8 8M12 4l-8 8" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" /></svg>
      </button>
    </header>
    <ol ref="list">
      <li v-for="u in conversation" :key="u.id" :class="u.role">{{ u.text }}</li>
      <li v-if="!conversation.length" class="empty">Nothing said yet.</li>
    </ol>
  </aside>
</template>

<style scoped>
.drawer {
  position: fixed; top: 0; right: 0; bottom: 0; width: min(360px, 100vw); z-index: 30;
  background: var(--bg-sheet); border-left: 1px solid var(--line);
  display: flex; flex-direction: column;
}
header { display: flex; justify-content: space-between; align-items: center; padding: 18px 18px 10px; font-size: 13px; color: var(--text-2); }
.x { width: 28px; height: 28px; border-radius: 50%; border: 0; background: rgba(255, 255, 255, 0.06); display: grid; place-items: center; }
ol { list-style: none; margin: 0; padding: 8px 18px 24px; overflow: auto; flex: 1; display: flex; flex-direction: column; gap: 10px; }
li { font-size: 14px; line-height: 1.45; max-width: 88%; }
li.agent { color: var(--text); }
li.user { align-self: flex-end; color: var(--text-2); background: #222225; padding: 7px 11px; border-radius: 12px 12px 4px 12px; }
li.empty { color: var(--text-3); }
</style>
