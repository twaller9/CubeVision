<script setup lang="ts">
// Settings sheet behind the gear. The server owns settings: controls reflect
// snapshot.settings and send {"type":"settings"} changes. Demo tools live at the bottom.
import type { Settings, SimAction } from '~/utils/protocol'

defineEmits<{ close: [] }>()
const { snapshot, send, simulate, mock } = useSession()
const autoSolve = useState('auto-solve', () => false)
const showCamera = useState('show-camera', () => false)
const showHistory = useState('show-history', () => false)

const settings = computed<Settings>(() => ({
  voice_output: snapshot.value?.settings?.voice_output ?? 'web',
  mic_source: snapshot.value?.settings?.mic_source ?? 'glasses',
  level: snapshot.value?.settings?.level ?? '2look',
  mic: snapshot.value?.settings?.mic ?? 'on',
}))
function set<K extends keyof Settings>(k: K, v: Settings[K]) {
  if (settings.value[k] !== v) send({ type: 'settings', [k]: v } as { type: 'settings' } & Partial<Settings>)
}

const GROUPS = [
  { key: 'voice_output', label: 'Coach voice', options: [['web', 'This device'], ['glasses', 'Glasses']] },
  { key: 'mic_source', label: 'Microphone', options: [['glasses', 'Glasses'], ['web', 'This device']] },
  { key: 'mic', label: 'Listening', options: [['on', 'On'], ['off', 'Muted']] },
  { key: 'level', label: 'Method', options: [['2look', 'Beginner'], ['full', 'Full CFOP']] },
] as const

const DEMO: [SimAction, string][] = [
  ['live_scan', 'Scramble & scan'], ['next_move', 'Right move'], ['wrong_move', 'Wrong move'], ['drop', 'Drop'], ['rescan', 'Rescan'],
]
const question = ref('')
function ask() {
  const text = question.value.trim()
  if (!text) return
  send({ type: 'say', text })
  question.value = ''
}
const confirmReset = ref(false)
let confirmTimer: ReturnType<typeof setTimeout> | undefined
function startOver() {
  if (!confirmReset.value) {
    confirmReset.value = true
    confirmTimer = setTimeout(() => { confirmReset.value = false }, 3000)
    return
  }
  clearTimeout(confirmTimer)
  confirmReset.value = false
  autoSolve.value = false
  send({ type: 'reset' })
}
</script>

<template>
  <div class="panel" role="dialog" aria-label="Settings">
    <div class="group" v-for="g in GROUPS" :key="g.key">
      <span class="label">{{ g.label }}</span>
      <div class="seg" role="radiogroup" :aria-label="g.label">
        <button
          v-for="[value, text] in g.options" :key="value" type="button" role="radio"
          :aria-checked="settings[g.key] === value" :class="{ on: settings[g.key] === value }"
          @click="set(g.key, value as never)"
        >{{ text }}</button>
      </div>
    </div>

    <div class="row">
      <button type="button" class="ghost" @click="showHistory = !showHistory">Conversation</button>
      <button type="button" class="ghost" :class="{ danger: confirmReset }" @click="startOver">{{ confirmReset ? 'Tap again to start over' : 'Start over' }}</button>
    </div>

    <details class="demo" :open="mock">
      <summary>Demo{{ mock ? ' · mock backend' : '' }}</summary>
      <div class="demo-grid">
        <button v-for="[a, t] in DEMO" :key="a" type="button" class="ghost sm" @click="simulate(a)">{{ t }}</button>
      </div>
      <label class="toggle"><input v-model="autoSolve" type="checkbox"><span>Auto-solve</span></label>
      <label class="toggle"><input v-model="showCamera" type="checkbox"><span>Camera feed</span></label>
      <form class="ask" @submit.prevent="ask">
        <input v-model="question" type="text" placeholder="Ask the coach…" aria-label="Ask the coach">
        <button type="submit" class="ghost sm" :disabled="!question.trim()">Ask</button>
      </form>
    </details>
  </div>
</template>

<style scoped>
.panel {
  width: 320px; max-width: calc(100vw - 2 * var(--pad));
  background: var(--bg-sheet); border: 1px solid var(--line); border-radius: 16px;
  padding: 16px; display: flex; flex-direction: column; gap: 14px;
  box-shadow: 0 24px 60px -20px rgba(0, 0, 0, 0.8);
  max-height: calc(100dvh - 90px); overflow: auto;
}
.group { display: flex; flex-direction: column; gap: 7px; }
.label { font-size: 12px; color: var(--text-3); }
.seg { display: grid; grid-template-columns: 1fr 1fr; padding: 3px; background: #0e0e10; border: 1px solid var(--line); border-radius: 10px; }
.seg button {
  height: 32px; border: 0; border-radius: 7px; background: transparent; color: var(--text-2);
  font-size: 13px; font-weight: 500; transition: background-color 0.2s, color 0.2s;
}
.seg button.on { background: #2a2a2d; color: var(--text); }
.seg button:not(.on):hover { color: var(--text); }
.row { display: flex; gap: 8px; }
.row .ghost { flex: 1; }
.ghost {
  height: 34px; padding: 0 12px; border-radius: 9px; border: 1px solid var(--line-strong);
  background: transparent; color: var(--text); font-size: 13px; font-weight: 500;
  transition: background-color 0.2s, border-color 0.2s, color 0.2s;
}
.ghost:hover:not(:disabled) { background: rgba(255, 255, 255, 0.05); }
.ghost:disabled { opacity: 0.4; cursor: default; }
.ghost.danger { border-color: var(--error); color: var(--error); }
.ghost.sm { height: 30px; font-size: 12.5px; padding: 0 10px; }
.demo { border-top: 1px solid var(--line); padding-top: 12px; }
.demo summary { font-size: 12px; color: var(--text-3); cursor: pointer; list-style: none; display: flex; align-items: center; gap: 6px; }
.demo summary::-webkit-details-marker { display: none; }
.demo summary::before { content: ""; width: 6px; height: 6px; border-right: 1.5px solid currentColor; border-bottom: 1.5px solid currentColor; transform: rotate(-45deg); transition: transform 0.2s; margin-right: 2px; }
.demo[open] summary::before { transform: rotate(45deg); }
.demo-grid { display: flex; flex-wrap: wrap; gap: 6px; margin: 12px 0 10px; }
.toggle { display: flex; align-items: center; gap: 9px; font-size: 13px; color: var(--text-2); padding: 5px 0; cursor: pointer; }
.toggle input { appearance: none; width: 30px; height: 18px; border-radius: 9px; background: #2a2a2d; position: relative; margin: 0; transition: background-color 0.2s; cursor: pointer; }
.toggle input::after { content: ""; position: absolute; top: 2px; left: 2px; width: 14px; height: 14px; border-radius: 50%; background: var(--text-2); transition: transform 0.2s var(--ease-out), background-color 0.2s; }
.toggle input:checked { background: var(--text); }
.toggle input:checked::after { transform: translateX(12px); background: var(--bg); }
.ask { display: flex; gap: 6px; margin-top: 8px; }
.ask input {
  flex: 1; min-width: 0; height: 30px; padding: 0 10px; border-radius: 9px;
  border: 1px solid var(--line-strong); background: #0e0e10; font-size: 13px;
}
.ask input::placeholder { color: var(--text-3); }
</style>
