// Pure facelet model, mirroring backend/cubevision/cube.py exactly:
// +x = R, +y = U, +z = F; 54-char state, faces U R F D L B, each row-major as in the
// standard net. "R" is a clockwise quarter turn looking at the R face. Used to check that an
// animated move lands on the server's next display_state, and by the ?mock=1 driver.

export const FACES = 'URFDLB'
export type Face = 'U' | 'R' | 'F' | 'D' | 'L' | 'B'
export type V3 = [number, number, number]

export const NORMALS: Record<Face, V3> = {
  U: [0, 1, 0], R: [1, 0, 0], F: [0, 0, 1], D: [0, -1, 0], L: [-1, 0, 0], B: [0, 0, -1],
}

const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

/** Quarter turn of v, clockwise looking at the face with normal n. */
function rotateCw(v: V3, n: V3): V3 {
  const c = cross(n, v), d = dot(n, v)
  return [-c[0] + n[0] * d, -c[1] + n[1] * d, -c[2] + n[2] * d]
}

function rowCol(face: Face, [x, y, z]: V3): [number, number] {
  switch (face) {
    case 'U': return [z + 1, x + 1]
    case 'D': return [1 - z, x + 1]
    case 'F': return [1 - y, x + 1]
    case 'B': return [1 - y, 1 - x]
    case 'R': return [1 - y, 1 - z]
    case 'L': return [1 - y, z + 1]
  }
}

export interface StickerGeom { face: Face, pos: V3, normal: V3 }
/** index -> cubie position and outward normal */
export const STICKERS: StickerGeom[] = []
const key = (p: V3, n: V3) => `${p.join(',')}|${n.join(',')}`
const INDEX_OF = new Map<string, number>()
for (const [fi, face] of ([...FACES] as Face[]).entries()) {
  const n = NORMALS[face]
  for (const a of [-1, 0, 1]) for (const b of [-1, 0, 1]) {
    const p: V3 = n[0] ? [n[0], a, b] : n[1] ? [a, n[1], b] : [a, b, n[2]]
    const [r, c] = rowCol(face, p)
    const i = fi * 9 + r * 3 + c
    STICKERS[i] = { face, pos: p, normal: n }
    INDEX_OF.set(key(p, n), i)
  }
}

export const SOLVED_FACES = 'URFDLB'.split('').map(f => f.repeat(9)).join('')

// base -> [axis normal, layer predicate on p·n]
const LAYERS: Record<string, [V3, (d: number) => boolean]> = {}
for (const f of [...FACES] as Face[]) LAYERS[f] = [NORMALS[f], d => d === 1]
LAYERS.x = [NORMALS.R, () => true]
LAYERS.y = [NORMALS.U, () => true]
LAYERS.z = [NORMALS.F, () => true]

const perms = new Map<string, number[]>()
function quarterSrc(base: string): number[] {
  // src[j] = index whose sticker ends up at j after one clockwise quarter
  const [n, inLayer] = LAYERS[base]!
  const src = Array.from({ length: 54 }, (_, i) => i)
  STICKERS.forEach(({ pos, normal }, i) => {
    if (!inLayer(dot(pos, n))) return
    const j = INDEX_OF.get(key(rotateCw(pos, n), rotateCw(normal, n)))!
    src[j] = i
  })
  return src
}

export interface ParsedMove { base: string, turns: 1 | 2 | 3 }
const MOVE_RE = /^([URFDLBxyz])(2|')?$/
export function parseMove(token: string): ParsedMove | null {
  const m = MOVE_RE.exec(token.trim())
  if (!m) return null
  return { base: m[1]!, turns: m[2] === '2' ? 2 : m[2] === "'" ? 3 : 1 }
}

function srcFor(base: string) {
  let s = perms.get(base)
  if (!s) { s = quarterSrc(base); perms.set(base, s) }
  return s
}

export function splitMoves(alg: string | string[] | null | undefined): string[] {
  if (!alg) return []
  return Array.isArray(alg) ? alg : alg.split(/\s+/).filter(Boolean)
}

/** Apply face turns / whole-cube rotations to a 54-char state ('?' allowed). */
export function applyMoves(state: string, alg: string | string[]): string {
  let s = state
  for (const tok of splitMoves(alg)) {
    const m = parseMove(tok)
    if (!m) throw new Error(`bad move ${tok}`)
    const src = srcFor(m.base)
    for (let k = 0; k < m.turns; k++) {
      let out = ''
      for (let j = 0; j < 54; j++) out += s[src[j]!]
      s = out
    }
  }
  return s
}

export function invertMove(t: string) {
  return t.endsWith('2') ? t : t.endsWith("'") ? t.slice(0, -1) : `${t}'`
}
export function invertAlg(alg: string[]) {
  return [...alg].reverse().map(invertMove)
}

/** Angle (radians, right-handed about the face normal) of a face turn: R = -90°. */
export function moveAngle(m: ParsedMove) {
  return m.turns === 2 ? -Math.PI : m.turns === 3 ? Math.PI / 2 : -Math.PI / 2
}

/** Indices of the stickers that move with a face layer (the layer is p·n === 1). */
export function layerStickers(face: Face): number[] {
  const n = NORMALS[face]
  return STICKERS.flatMap((s, i) => (dot(s.pos, n) === 1 ? [i] : []))
}
