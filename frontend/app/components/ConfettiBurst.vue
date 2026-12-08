<script setup lang="ts">
// Full-screen canvas confetti: paper pieces in the six cube colours, fired from both lower
// corners, tumbling with drag and flutter. fire() is called by the parent; nothing persists.
const canvas = ref<HTMLCanvasElement>()
const COLORS = ['#f2f1ea', '#ffd21f', '#d8232a', '#ff7417', '#14b350', '#1565d8']
interface P { x: number, y: number, vx: number, vy: number, w: number, h: number, rot: number, vr: number, flip: number, vf: number, color: string, life: number }
let parts: P[] = []
let raf = 0
let last = 0

function fire() {
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return
  const c = canvas.value
  if (!c) return
  const W = window.innerWidth, H = window.innerHeight
  const n = Math.round(Math.min(260, Math.max(140, W / 5)))
  for (let i = 0; i < n; i++) {
    const left = i % 2 === 0
    const angle = 0.3 + Math.random() * 0.55 // radians from vertical, toward the centre
    const speed = (0.95 + Math.random() * 0.6) * Math.sqrt(H) * 52
    parts.push({
      x: left ? -10 : W + 10, y: H * (0.78 + Math.random() * 0.12),
      vx: (left ? 1 : -1) * Math.sin(angle) * speed, vy: -Math.cos(angle) * speed,
      w: 7 + Math.random() * 6, h: 4 + Math.random() * 5,
      rot: Math.random() * Math.PI, vr: (Math.random() - 0.5) * 12,
      flip: Math.random() * Math.PI, vf: 6 + Math.random() * 10,
      color: COLORS[i % COLORS.length]!, life: 0,
    })
  }
  if (!raf) { last = performance.now(); raf = requestAnimationFrame(tick) }
}

function tick(now: number) {
  const c = canvas.value
  if (!c) { raf = 0; return }
  const dt = Math.min(0.033, (now - last) / 1000)
  last = now
  const dpr = Math.min(2, window.devicePixelRatio || 1)
  const W = window.innerWidth, H = window.innerHeight
  if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr) }
  const g = c.getContext('2d')!
  g.setTransform(dpr, 0, 0, dpr, 0, 0)
  g.clearRect(0, 0, W, H)
  const G = 900, DRAG = 1.9
  parts = parts.filter(p => p.y < H + 40 && p.life < 7)
  for (const p of parts) {
    p.life += dt
    p.vy += G * dt
    const d = Math.exp(-DRAG * dt)
    p.vx *= d; p.vy = p.vy * d + (1 - d) * 140 // terminal flutter speed
    p.x += (p.vx + Math.sin(p.life * 3 + p.flip) * 30) * dt
    p.y += p.vy * dt
    p.rot += p.vr * dt
    p.flip += p.vf * dt
    g.save()
    g.translate(p.x, p.y)
    g.rotate(p.rot)
    g.scale(1, Math.cos(p.flip))
    g.globalAlpha = Math.min(1, (7 - p.life) / 1.2)
    g.fillStyle = p.color
    g.fillRect(-p.w / 2, -p.h / 2, p.w, p.h)
    g.restore()
  }
  if (parts.length) raf = requestAnimationFrame(tick)
  else { raf = 0; g.clearRect(0, 0, W, H) }
}

onBeforeUnmount(() => cancelAnimationFrame(raf))
defineExpose({ fire })
</script>

<template>
  <canvas ref="canvas" class="confetti" aria-hidden="true" />
</template>

<style scoped>
.confetti { position: fixed; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: 40; }
</style>
