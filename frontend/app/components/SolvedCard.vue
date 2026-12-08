<script setup lang="ts">
import type { Breakdown } from '~/utils/protocol'

const props = defineProps<{ breakdown: Breakdown | null }>()
defineEmits<{ again: [] }>()

const fmt = (s: number) => {
  const t = Math.max(0, Math.round(s))
  return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, '0')}`
}
const NAMES: Record<string, string> = { cross: 'Cross', f2l: 'F2L', oll: 'Top face', pll: 'Finish', auf: 'Finish' }
const TONES = ['#f2f1ea', '#c9c8c2', '#9f9e99', '#7a7975', '#5c5b58']
const phases = computed(() => {
  const list = props.breakdown?.phases ?? []
  const total = list.reduce((a, p) => a + p.seconds, 0) || 1
  return list.map((p, i) => ({ ...p, name: NAMES[p.phase] ?? p.title, share: p.seconds / total, tone: TONES[i % TONES.length] }))
})
</script>

<template>
  <section class="card" aria-labelledby="solved-title">
    <header>
      <h2 id="solved-title">Solved</h2>
      <p v-if="breakdown" class="time">{{ fmt(breakdown.total_seconds) }}</p>
    </header>
    <dl v-if="breakdown" class="stats">
      <div><dt>Moves</dt><dd>{{ breakdown.total_moves }}</dd></div>
      <div><dt>Mistakes</dt><dd>{{ breakdown.mistakes }}</dd></div>
      <div v-if="breakdown.rescans"><dt>Rescans</dt><dd>{{ breakdown.rescans }}</dd></div>
      <div v-if="breakdown.questions"><dt>Questions</dt><dd>{{ breakdown.questions }}</dd></div>
    </dl>
    <div v-if="phases.length" class="timeline">
      <div class="bar">
        <span v-for="p in phases" :key="p.phase" :style="{ flexGrow: p.share, background: p.tone }" :title="`${p.name}: ${fmt(p.seconds)}`" />
      </div>
      <ul class="legend">
        <li v-for="p in phases" :key="p.phase">
          <i :style="{ background: p.tone }" />
          <span class="n">{{ p.name }}</span>
          <span class="v">{{ fmt(p.seconds) }} · {{ p.moves }} moves</span>
        </li>
      </ul>
    </div>
    <p v-if="breakdown?.summary" class="summary">{{ breakdown.summary }}</p>
    <p v-if="breakdown?.tip" class="tip"><span>Next time</span>{{ breakdown.tip }}</p>
    <button type="button" class="again" @click="$emit('again')">Go again</button>
  </section>
</template>

<style scoped>
.card {
  width: min(460px, 100%); margin: 0 auto; text-align: left;
  background: var(--bg-sheet); border: 1px solid var(--line); border-radius: 18px;
  padding: 22px 22px 20px;
  box-shadow: 0 30px 80px -30px rgba(0, 0, 0, 0.8);
}
header { display: flex; align-items: baseline; justify-content: space-between; gap: 16px; }
h2 { margin: 0; font-family: var(--font-display); font-weight: 600; font-size: 22px; letter-spacing: -0.01em; }
.time { margin: 0; font-family: var(--font-display); font-weight: 500; font-size: 34px; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
.stats { display: flex; gap: 22px; margin: 6px 0 18px; }
.stats div { display: flex; flex-direction: column-reverse; }
dt { font-size: 12px; color: var(--text-3); }
dd { margin: 0; font-size: 17px; font-weight: 500; font-variant-numeric: tabular-nums; }
.bar { display: flex; gap: 2px; height: 8px; border-radius: 4px; overflow: hidden; }
.bar span { display: block; flex-basis: 0; min-width: 3px; }
.legend { list-style: none; margin: 12px 0 0; padding: 0; display: grid; gap: 6px; }
.legend li { display: grid; grid-template-columns: 8px 1fr auto; align-items: center; gap: 10px; font-size: 13px; }
.legend i { width: 8px; height: 8px; border-radius: 2px; }
.legend .n { color: var(--text); }
.legend .v { color: var(--text-2); font-variant-numeric: tabular-nums; }
.summary { margin: 18px 0 0; color: var(--text); font-size: 14.5px; line-height: 1.5; }
.tip { margin: 10px 0 0; color: var(--text-2); font-size: 14px; line-height: 1.5; }
.tip span { display: block; font-size: 12px; color: var(--text-3); margin-bottom: 2px; }
.again {
  margin-top: 20px; width: 100%; height: 44px; border: 0; border-radius: 11px;
  background: var(--text); color: var(--bg); font-weight: 600; font-size: 15px;
  transition: transform 0.15s var(--ease-out), background-color 0.2s;
}
.again:hover { background: #fff; }
.again:active { transform: scale(0.985); }
@media (max-width: 640px) {
  .card { padding: 18px 16px 16px; border-radius: 16px; }
  .time { font-size: 28px; }
  .summary, .tip { font-size: 13.5px; }
}
</style>
