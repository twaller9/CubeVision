<script setup lang="ts" generic="T extends string">
// A segmented radio group: one Tab stop (the checked option), arrow keys move and select,
// disabled options are skipped. Each option can carry a second line (e.g. a model name)
// and a small dot (e.g. "this one is in use").
export interface SegOption<V extends string = string> {
  value: V
  label: string
  sub?: string
  disabled?: boolean
  /** why it is disabled; shown as the second line and as a tooltip */
  reason?: string
  dot?: 'ok' | 'warn' | null
}

const props = defineProps<{ modelValue: T, options: SegOption<T>[], label: string, describedby?: string }>()
const emit = defineEmits<{ 'update:modelValue': [v: T] }>()
const btns = ref<HTMLButtonElement[]>([])

// the Tab stop: the checked option, or the first enabled one when the checked one is disabled
const stop = computed(() => {
  const i = props.options.findIndex(o => o.value === props.modelValue && !o.disabled)
  return i >= 0 ? i : props.options.findIndex(o => !o.disabled)
})

function pick(i: number) {
  const o = props.options[i]
  if (!o || o.disabled) return
  if (o.value !== props.modelValue) emit('update:modelValue', o.value)
}

function onKey(e: KeyboardEvent, i: number) {
  const dir = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0
  if (!dir) return
  e.preventDefault()
  const n = props.options.length
  for (let k = 1; k <= n; k++) {
    const j = (i + dir * k + n) % n
    if (!props.options[j]!.disabled) { pick(j); btns.value[j]?.focus(); return }
  }
}
</script>

<template>
  <div class="seg" role="radiogroup" :aria-label="label" :aria-describedby="describedby" :class="{ tall: options.some(o => o.sub || o.reason) }">
    <button
      v-for="(o, i) in options" :key="o.value" ref="btns" type="button" role="radio"
      :aria-checked="o.value === modelValue" :class="{ on: o.value === modelValue }"
      :disabled="o.disabled" :title="o.disabled ? o.reason : undefined"
      :tabindex="i === stop ? 0 : -1"
      @click="pick(i)" @keydown="onKey($event, i)"
    >
      <span class="main">
        <i v-if="o.dot" class="dot" :class="o.dot" aria-hidden="true" />{{ o.label }}
      </span>
      <span v-if="o.disabled && o.reason" class="sub">{{ o.reason }}</span>
      <span v-else-if="o.sub" class="sub">{{ o.sub }}</span>
    </button>
  </div>
</template>

<style scoped>
.seg {
  display: grid; grid-auto-columns: 1fr; grid-auto-flow: column; gap: 2px;
  padding: 3px; background: #0e0e10; border: 1px solid var(--line); border-radius: 10px;
}
.seg button {
  min-width: 0; height: 32px; padding: 0 10px; border: 0; border-radius: 7px; background: transparent; color: var(--text-2);
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 1px;
  font-size: 13px; font-weight: 500; transition: background-color 0.2s, color 0.2s;
}
.seg.tall button { height: 44px; }
.seg button.on { background: #2a2a2d; color: var(--text); }
.seg button:not(.on):not(:disabled):hover { color: var(--text); }
.seg button:disabled { cursor: not-allowed; color: var(--text-3); }
.seg button.on:disabled { background: #1d1d20; }
.main { display: inline-flex; align-items: center; gap: 6px; max-width: 100%; }
.sub {
  max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  font-size: 11.5px; font-weight: 400; color: var(--text-3);
}
.seg button.on .sub { color: var(--text-2); }
.dot { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; }
.dot.ok { background: var(--ok); }
.dot.warn { background: var(--undo); }
</style>
