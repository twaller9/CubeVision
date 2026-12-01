<script setup lang="ts">
const { transcript, listen, clearConversation } = useConversation()
const list = ref<HTMLElement>()

watch(() => transcript.value.length, async () => {
  await nextTick()
  list.value?.scrollTo({ top: list.value.scrollHeight, behavior: 'smooth' })
})
</script>

<template>
  <section class="transcript" aria-label="Conversation transcript">
    <button v-if="transcript.length" type="button" class="clear" @click="clearConversation">Clear</button>
    <ol ref="list" aria-live="polite">
      <li v-if="!transcript.length" class="empty">Turn on the mic and say something.</li>
      <li v-for="u in transcript" :key="u.id" :class="u.role">
        <span class="who">{{ u.role === 'user' ? 'You' : 'Agent' }}</span>
        <p>{{ u.text }}</p>
      </li>
      <li v-if="listen === 'speech' || listen === 'processing'" class="user pending">
        <span class="who">You</span>
        <p>{{ listen === 'speech' ? '…' : 'Transcribing…' }}</p>
      </li>
    </ol>
  </section>
</template>

<style scoped>
.transcript { position: absolute; inset: 0; display: flex; flex-direction: column; }
.clear {
  position: absolute; top: 10px; right: 12px; z-index: 1;
  font: inherit; font-size: 12px; color: #8E8E93; background: rgba(28, 28, 30, 0.85);
  border: 1px solid var(--header-border); border-radius: 999px; padding: 3px 10px; cursor: pointer;
}
.clear:hover { color: var(--text); }
ol {
  list-style: none; margin: 0; padding: 16px 18px;
  flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 10px;
}
li { max-width: 85%; }
li.user { align-self: flex-end; text-align: right; }
li.agent { align-self: flex-start; }
.who { display: block; font-size: 11px; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase; color: #8E8E93; margin-bottom: 2px; }
p { margin: 0; font-size: 15px; line-height: 1.35; padding: 8px 12px; border-radius: 14px; background: #2C2C2E; display: inline-block; text-align: left; }
.user p { background: var(--link); color: #fff; }
.pending p { opacity: 0.6; }
.empty { align-self: center; margin: auto; color: #8E8E93; font-size: 14px; max-width: none; }
</style>
