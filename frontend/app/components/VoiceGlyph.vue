<script setup lang="ts">
import type { VoiceState } from '~/utils/protocol'

defineProps<{ state: VoiceState }>()
const LABEL: Record<VoiceState, string> = { idle: 'Coach idle', hearing: 'Listening', thinking: 'Thinking', speaking: 'Coach speaking' }
</script>

<template>
  <span class="glyph" :class="state" role="status" :aria-label="LABEL[state]" :title="LABEL[state]">
    <i v-for="n in 4" :key="n" :style="{ '--i': n }" />
  </span>
</template>

<style scoped>
.glyph { display: inline-flex; align-items: center; gap: 2.5px; height: 16px; width: 20px; }
i {
  display: block; width: 3px; height: 3px; border-radius: 2px;
  background: var(--text-3);
  transition: background-color 0.3s, height 0.3s var(--ease-out);
}
.idle i { animation: breathe 3.2s ease-in-out infinite; animation-delay: calc(var(--i) * 0.18s); }
.thinking i { background: var(--text-2); animation: wave 1.1s ease-in-out infinite; animation-delay: calc(var(--i) * 0.12s); }
.hearing i { background: var(--text); animation: talk 0.62s ease-in-out infinite alternate; animation-delay: calc(var(--i) * -0.23s); }
.speaking i { background: var(--text); animation: talk 0.42s ease-in-out infinite alternate; animation-delay: calc(var(--i) * -0.17s); }
.speaking i:nth-child(2), .speaking i:nth-child(3) { animation-duration: 0.34s; }
@keyframes breathe { 0%, 100% { opacity: 0.5 } 50% { opacity: 1 } }
@keyframes wave { 0%, 100% { transform: translateY(0); } 40% { transform: translateY(-3px); } }
@keyframes talk { from { height: 3px; } to { height: 15px; } }
</style>
