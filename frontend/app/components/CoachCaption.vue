<script setup lang="ts">
import type { NextMove, VoiceState } from '~/utils/protocol'

/** Scan checklist: one entry per side (by centre colour) with how many of its 9 stickers are read. */
export interface ScanGuide { faces: { c: string, n: number }[], next: string }

defineProps<{
  main: string
  move: NextMove | null
  aside: string
  user: string
  voice: VoiceState
  alert: { text: string, tone: 'error' | 'warn', key: number } | null
  scan?: ScanGuide | null
}>()

// sticker colours, matching the 3D cube
const SWATCH: Record<string, string> = {
  W: '#f2f1ea', Y: '#ffd21f', R: '#d8232a', O: '#ff7417', G: '#14b350', B: '#1565d8',
}
const NAMES: Record<string, string> = { W: 'white', Y: 'yellow', R: 'red', O: 'orange', G: 'green', B: 'blue' }
</script>

<template>
  <section class="caption" aria-live="polite">
    <div class="meta">
      <VoiceGlyph :state="voice" />
      <Transition name="chip" mode="out-in">
        <span v-if="move?.kind === 'undo'" :key="`undo${move.move}`" class="chip undo" :title="`Undo: ${move.move}`">
          Undo<span class="nota">{{ move.move }}</span>
        </span>
        <span v-else-if="move" :key="move.move" class="chip plan" :title="`Move in cube notation: ${move.move}`">{{ move.move }}</span>
      </Transition>
      <ul v-if="scan" class="sides" aria-label="Sides read">
        <li
          v-for="f in scan.faces" :key="f.c" :class="{ done: f.n >= 9, seen: f.n > 0 }"
          :style="{ '--sw': SWATCH[f.c], '--fill': `${Math.round(f.n / 9 * 100)}%` }"
          :title="`${NAMES[f.c]} side: ${f.n >= 9 ? 'read' : f.n ? `${f.n} of 9 stickers` : 'not seen yet'}`"
          :aria-label="`${NAMES[f.c]} side ${f.n >= 9 ? 'read' : f.n ? `${f.n} of 9` : 'not seen'}`"
        />
      </ul>
      <Transition name="fade">
        <span v-if="alert" :key="alert.key" class="alert" :class="alert.tone">{{ alert.text }}</span>
      </Transition>
    </div>
    <Transition name="aside" mode="out-in">
      <p v-if="aside" :key="aside" class="aside">{{ aside }}</p>
      <p v-else-if="scan?.next" :key="scan.next" class="aside next">{{ scan.next }}</p>
    </Transition>
    <Transition name="line" mode="out-in">
      <h1 :key="main" class="main" :class="{ undo: move?.kind === 'undo' }">{{ main }}</h1>
    </Transition>
    <p class="user" :class="{ on: !!user }">
      <span v-if="user">{{ user }}</span>
    </p>
  </section>
</template>

<style scoped>
.caption {
  display: flex; flex-direction: column; align-items: center; text-align: center;
  width: min(860px, 100%); margin: 0 auto;
}
.meta { display: flex; align-items: center; gap: 12px; height: 30px; margin-bottom: 12px; }
.chip {
  font-weight: 600; font-size: 12px; letter-spacing: 0.01em;
  height: 24px; padding: 0 9px; border-radius: 7px;
  display: inline-flex; align-items: center; justify-content: center; gap: 8px;
  color: var(--bg); background: var(--plan);
}
.chip.undo { background: var(--undo); }
.chip.plan {
  font-family: var(--font-display); font-size: 14px; min-width: 24px;
  background: rgba(255, 255, 255, 0.1); color: var(--text);
}
.nota { font-family: var(--font-display); font-size: 13px; padding-left: 7px; border-left: 1px solid rgba(0, 0, 0, 0.25); }
.sides { list-style: none; margin: 0; padding: 0; display: flex; gap: 7px; }
.sides li {
  width: 14px; height: 14px; border-radius: 4px; box-sizing: border-box;
  border: 1.5px solid color-mix(in srgb, var(--sw) 45%, transparent);
  /* fills bottom-up as the side's stickers are read */
  background: linear-gradient(to top, var(--sw) var(--fill), transparent var(--fill));
  opacity: 0.5; transition: opacity 0.3s, transform 0.3s var(--ease-out);
}
.sides li.seen { opacity: 0.85; }
.sides li.done { opacity: 1; border-color: var(--sw); transform: scale(1.08); }
.aside.next { color: var(--text); font-weight: 500; }
.alert { font-size: 12.5px; font-weight: 500; }
.alert.error { color: var(--error); }
.alert.warn { color: var(--undo); }
.aside {
  margin: 0 0 10px; font-size: 15px; color: var(--text-2); max-width: 46ch;
  text-wrap: balance;
}
.main {
  margin: 0; font-family: var(--font-display); font-weight: 500;
  font-size: clamp(20px, min(3.4vw, 4.4vh), 40px); line-height: 1.14; letter-spacing: -0.018em;
  text-wrap: balance; max-width: 26ch; min-height: 1.14em;
}
.main.undo { color: #ffe1ad; }
.user {
  margin: 14px 0 0; min-height: 20px; font-size: 14px; color: var(--text-3);
  transition: opacity 0.4s; opacity: 0; max-width: 60ch;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.user.on { opacity: 1; }
.user span::before { content: "You  "; color: var(--text-3); font-weight: 500; white-space: pre; }
.user span { color: var(--text-2); }

.line-enter-active { transition: opacity 0.38s var(--ease-out), transform 0.38s var(--ease-out); }
.line-leave-active { transition: opacity 0.16s ease-in, transform 0.16s ease-in; }
.line-enter-from { opacity: 0; transform: translateY(8px); }
.line-leave-to { opacity: 0; transform: translateY(-4px); }
.chip-enter-active { transition: opacity 0.25s, transform 0.3s var(--ease-out); }
.chip-leave-active { transition: opacity 0.12s, transform 0.12s; }
.chip-enter-from { opacity: 0; transform: scale(0.85); }
.chip-leave-to { opacity: 0; transform: scale(0.95); }
.aside-enter-active, .aside-leave-active, .fade-enter-active, .fade-leave-active { transition: opacity 0.3s; }
.aside-enter-from, .aside-leave-to, .fade-enter-from, .fade-leave-to { opacity: 0; }
@media (max-width: 640px) {
  .meta { margin-bottom: 8px; }
  .aside { font-size: 14px; }
  .user { margin-top: 10px; font-size: 13px; }
}
</style>
