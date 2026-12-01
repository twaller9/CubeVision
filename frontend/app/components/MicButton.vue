<script setup lang="ts">
const { connected, micOn, listen, error, toggleMic } = useConversation()

const label = computed(() => {
  if (!connected.value) return 'Connecting…'
  if (!micOn.value) return 'Start talking'
  return { speech: 'Hearing you…', processing: 'Transcribing…' }[listen.value as string] ?? 'Listening'
})
</script>

<template>
  <div class="mic">
    <span v-if="error" class="err" :title="error">Mic error</span>
    <button
      type="button"
      :class="{ on: micOn, active: listen === 'speech' }"
      :disabled="!connected && !micOn"
      :aria-pressed="micOn"
      @click="toggleMic"
    >
      <span class="dot" aria-hidden="true" />
      {{ label }}
    </button>
  </div>
</template>

<style scoped>
.mic { display: flex; align-items: center; gap: 12px; }
.err { font-size: 13px; color: #FF6961; }
button {
  display: inline-flex; align-items: center; gap: 8px;
  font: inherit; font-size: 14px; font-weight: 500;
  color: var(--text); background: var(--shape);
  border: 1px solid var(--header-border); border-radius: 999px;
  padding: 6px 14px; cursor: pointer;
}
button:disabled { opacity: 0.5; cursor: default; }
.dot { width: 8px; height: 8px; border-radius: 50%; background: #8E8E93; transition: background 0.2s, box-shadow 0.2s; }
.on .dot { background: var(--link); }
.active .dot { background: #30D158; box-shadow: 0 0 0 4px rgba(48, 209, 88, 0.25); }
</style>
