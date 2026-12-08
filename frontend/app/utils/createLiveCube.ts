import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { applyMoves, layerStickers, moveAngle, NORMALS, parseMove, splitMoves, STICKERS, type Face } from './cubeModel'

// The 3D cube on the companion page. Framework-free: give it a container, then
//   reset(state)          paint immediately (connect / reconnect)
//   sync(state)           queue a reconcile to the server's display_state
//   turns(moves)          queue crisp layer turns (moves the user did)
//   reorient(rot, state)  queue the whole-cube rotation from scan frame to solving frame
//   setPreview(move)      loop a demo of the move to do next (turn, hold, ease back, rest)
//   highlight(indices)    step-done emphasis
// Conventions are those of backend/cubevision/cube.py (see cubeModel.ts): +x = R, +y = U,
// +z = F, and "R" is clockwise looking at R, i.e. -90° about +x.

export const STICKER_HEX: Record<string, number> = {
  W: 0xf2f1ea, Y: 0xffd21f, R: 0xd8232a, O: 0xff7417, G: 0x14b350, B: 0x1565d8,
}
const UNKNOWN_HEX = 0x24262b
// how much the stickers outside the turning layer / highlighted step are darkened (1 = not at all)
const PREVIEW_DIM = 0.72
const HIGHLIGHT_DIM = 0.55
const PLAN_HEX = 0xf4f3ee
const UNDO_HEX = 0xffad1f
const ERROR_HEX = 0xff3b30

const ease = {
  outBack: (t: number) => { const c = 1.7; return 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2 },
  outCubic: (t: number) => 1 - (1 - t) ** 3,
  inOut: (t: number) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2),
  inOutSine: (t: number) => -(Math.cos(Math.PI * t) - 1) / 2,
}

export type CubeMode = 'scanning' | 'solving' | 'solved'

export interface LiveCube {
  reset(state: string): void
  sync(state: string, opts?: { reveal?: boolean }): void
  turns(moves: string[], opts?: { error?: boolean }): void
  reorient(rotation: string, state: string): void
  setPreview(move: string | null, kind?: 'plan' | 'undo'): void // queued after pending turns
  highlight(indices: number[]): void
  then(fn: () => void): void
  setMode(mode: CubeMode): void
  /** fit the cube into the viewport minus these insets (px): top bar, caption, cards */
  setFrame(insets: { top: number, right: number, bottom: number, left: number }): void
  dispose(): void
}

function rotationQuat(rotation: string) {
  // whole-cube rotations x/y/z (with ' or 2) in fixed axes, applied left to right
  const q = new THREE.Quaternion()
  const axes: Record<string, THREE.Vector3> = { x: new THREE.Vector3(1, 0, 0), y: new THREE.Vector3(0, 1, 0), z: new THREE.Vector3(0, 0, 1) }
  for (const tok of splitMoves(rotation)) {
    const m = parseMove(tok)
    if (!m || !axes[m.base]) continue
    q.premultiply(new THREE.Quaternion().setFromAxisAngle(axes[m.base]!, moveAngle(m)))
  }
  return q
}

function roundedSquare(size: number, r: number) {
  const s = size / 2, shape = new THREE.Shape()
  shape.moveTo(-s + r, -s)
  shape.lineTo(s - r, -s); shape.quadraticCurveTo(s, -s, s, -s + r)
  shape.lineTo(s, s - r); shape.quadraticCurveTo(s, s, s - r, s)
  shape.lineTo(-s + r, s); shape.quadraticCurveTo(-s, s, -s, s - r)
  shape.lineTo(-s, -s + r); shape.quadraticCurveTo(-s, -s, -s + r, -s)
  return shape
}

export function createLiveCube(container: HTMLElement): LiveCube {
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: false })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
  renderer.setClearColor(0x000000, 0)
  renderer.toneMapping = THREE.NeutralToneMapping
  const canvas = renderer.domElement
  canvas.style.cssText = 'display:block;width:100%;height:100%;touch-action:none;outline:none'
  container.prepend(canvas)

  const scene = new THREE.Scene()
  const pmrem = new THREE.PMREMGenerator(renderer)
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture
  scene.environmentIntensity = 0.5
  scene.add(new THREE.HemisphereLight(0xffffff, 0x20242c, 0.55))
  const keyLight = new THREE.DirectionalLight(0xffffff, 1.5)
  keyLight.position.set(3, 8, 6)
  scene.add(keyLight)
  const rim = new THREE.DirectionalLight(0xbfd4ff, 0.5)
  rim.position.set(-6, 2, -5)
  scene.add(rim)

  // Camera: the user holds the cube with U on top, F toward them, R on the right.
  const camera = new THREE.PerspectiveCamera(26, 1, 0.1, 100)
  const HOME_DIR = new THREE.Vector3(0.62, 0.55, 1).normalize()
  let homeDist = 14
  camera.position.copy(HOME_DIR).multiplyScalar(homeDist)
  const controls = new OrbitControls(camera, canvas)
  controls.enableDamping = true
  controls.dampingFactor = 0.08
  controls.enablePan = false
  controls.enableZoom = false
  controls.rotateSpeed = 0.7
  let returnAt = 0, dragging = false
  controls.addEventListener('start', () => { dragging = true; returnAt = Infinity })
  controls.addEventListener('end', () => { dragging = false; returnAt = performance.now() + 2200 })

  // soft contact shadow
  const shadowTex = (() => {
    const c = document.createElement('canvas'); c.width = c.height = 128
    const g = c.getContext('2d')!
    const grd = g.createRadialGradient(64, 64, 0, 64, 64, 64)
    grd.addColorStop(0, 'rgba(0,0,0,0.55)'); grd.addColorStop(0.6, 'rgba(0,0,0,0.18)'); grd.addColorStop(1, 'rgba(0,0,0,0)')
    g.fillStyle = grd; g.fillRect(0, 0, 128, 128)
    return new THREE.CanvasTexture(c)
  })()
  const shadow = new THREE.Mesh(new THREE.PlaneGeometry(6.5, 6.5), new THREE.MeshBasicMaterial({ map: shadowTex, transparent: true, depthWrite: false }))
  shadow.rotation.x = -Math.PI / 2
  shadow.position.y = -2.45
  scene.add(shadow)

  const root = new THREE.Group() // presentation motion (turntable, nod, celebration)
  scene.add(root)
  const cube = new THREE.Group() // frame rotation (scan -> solving)
  root.add(cube)

  const bodyMat = new THREE.MeshStandardMaterial({ color: 0x0b0c0e, roughness: 0.6, metalness: 0.05 })
  const bodyGeo = new RoundedBoxGeometry(0.98, 0.98, 0.98, 4, 0.1)
  type Piece = { mesh: THREE.Object3D, coord: [number, number, number], homePos: THREE.Vector3, homeQuat: THREE.Quaternion }
  const pieces: Piece[] = []
  const addPiece = (mesh: THREE.Object3D, coord: [number, number, number]) => {
    cube.add(mesh)
    pieces.push({ mesh, coord, homePos: mesh.position.clone(), homeQuat: mesh.quaternion.clone() })
  }
  for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) for (const z of [-1, 0, 1]) {
    if (!x && !y && !z) continue
    const m = new THREE.Mesh(bodyGeo, bodyMat)
    m.position.set(x, y, z)
    addPiece(m, [x, y, z])
  }

  // Stickerless-style tiles: nearly the full face, slightly raised, rounded.
  const tileGeo = new THREE.ExtrudeGeometry(roundedSquare(0.84, 0.13), {
    depth: 0.015, bevelEnabled: true, bevelThickness: 0.012, bevelSize: 0.012, bevelSegments: 2, curveSegments: 6,
  })
  const Z = new THREE.Vector3(0, 0, 1)
  interface Sticker {
    mesh: THREE.Mesh, mat: THREE.MeshStandardMaterial, char: string,
    color: THREE.Color, scale: number, dim: number, dimTarget: number, glow: number, // emissive glow, always in the sticker's own colour (never another hue)
    anim: Tween | null, // the one colour/scale animation this sticker may have; a newer one replaces it
  }
  const stickers: Sticker[] = STICKERS.map(({ pos, normal }) => {
    const mat = new THREE.MeshStandardMaterial({ color: UNKNOWN_HEX, roughness: 0.38, metalness: 0, emissive: 0x000000 })
    const mesh = new THREE.Mesh(tileGeo, mat)
    const n = new THREE.Vector3(...normal)
    mesh.position.set(...pos).addScaledVector(n, 0.478)
    mesh.quaternion.setFromUnitVectors(Z, n)
    addPiece(mesh, pos)
    return { mesh, mat, char: '?', color: new THREE.Color(UNKNOWN_HEX), scale: 0.9, dim: 1, dimTarget: 1, glow: 0, anim: null }
  })
  let model = '?'.repeat(54) // what is painted right now

  // ---------------------------------------------------------------- tweens
  type Tween = { start: number, duration: number, update: (t: number) => void, done?: () => void, dead?: boolean }
  let tweens: Tween[] = []
  const tween = (duration: number, update: Tween['update'], delay = 0, done?: () => void) => {
    const tw = { start: performance.now() + delay, duration: reduceMotion ? Math.min(duration, 150) : duration, update, done }
    tweens.push(tw)
    return tw
  }
  const hexOf = (c: string) => (c === '?' ? UNKNOWN_HEX : STICKER_HEX[c] ?? 0x777777)

  function own(s: Sticker, tw: Tween | null) {
    if (s.anim) s.anim.dead = true
    s.anim = tw
  }
  function paintNow(state: string) {
    for (let i = 0; i < 54; i++) {
      const s = stickers[i]!, c = state[i] ?? '?'
      own(s, null)
      s.char = c
      s.color.set(hexOf(c))
      s.scale = c === '?' ? 0.9 : 1
      s.glow = 0
    }
    model = state
  }

  // A sticker only ever shows one of the six cube colours, the unknown grey, or a blend of grey
  // with ONE cube colour (fading in/out). Blending two cube colours (blue->red = purple) is never
  // allowed: a change between two known colours snaps, with a small scale pop instead. While a
  // bad scan flips a sticker many times a second, every restart starts from a pure colour/grey.
  function syncNow(state: string, reveal: boolean) {
    let delay = 0
    for (let i = 0; i < 54; i++) {
      const s = stickers[i]!, was = model[i], now = state[i] ?? '?'
      if (was === now) continue
      s.char = now
      const to = new THREE.Color(hexOf(now))
      if (now === '?') {
        // fade out: from whatever this sticker shows now (one hue, or grey) to grey
        const from = s.color.clone(), s0 = s.scale
        own(s, tween(260, (t) => { s.color.lerpColors(from, to, t); s.scale = s0 + (0.9 - s0) * ease.outCubic(t) }))
      } else if (was === '?' && reveal) {
        own(s, null)
        s.color.copy(to); s.scale = 0.3
        own(s, tween(520, (t) => { s.scale = 0.3 + 0.7 * ease.outBack(t); s.glow = (1 - t) * 0.6 }, delay))
        delay += 28
      } else if (was === '?') {
        // fade in from grey (never from a half-faded previous colour: that would mix two hues)
        const from = new THREE.Color(UNKNOWN_HEX)
        s.color.copy(from)
        own(s, tween(300, (t) => { s.color.lerpColors(from, to, ease.outCubic(t)); s.scale = 0.9 + 0.1 * ease.outCubic(t) }))
      } else {
        // known -> another known colour: snap, and pop the tile so the change is still noticed
        s.color.copy(to)
        own(s, tween(240, (t) => { s.scale = 0.84 + 0.16 * ease.outBack(t) }))
      }
    }
    model = state
  }

  // ---------------------------------------------------------------- layer turns
  const pivot = new THREE.Group()
  cube.add(pivot)
  let attachedFace: Face | null = null
  function attachLayer(face: Face) {
    if (attachedFace === face) return
    detachLayer()
    const n = NORMALS[face]
    const k = n.findIndex(v => v !== 0)
    pivot.quaternion.identity()
    for (const p of pieces) if (p.coord[k] === n[k]) pivot.attach(p.mesh)
    attachedFace = face
  }
  function detachLayer() {
    if (!attachedFace) return
    for (const p of pieces) {
      if (p.mesh.parent !== pivot) continue
      cube.attach(p.mesh)
      p.mesh.position.copy(p.homePos)
      p.mesh.quaternion.copy(p.homeQuat)
    }
    pivot.quaternion.identity()
    attachedFace = null
  }
  const setPivot = (face: Face, angle: number) => pivot.quaternion.setFromAxisAngle(new THREE.Vector3(...NORMALS[face]), angle)

  type Op =
    | { k: 'turn', move: string, error: boolean }
    | { k: 'sync', state: string, reveal: boolean }
    | { k: 'reorient', rotation: string, state: string }
    | { k: 'preview', move: string | null, kind: 'plan' | 'undo' }
    | { k: 'fn', fn: () => void }
  let ops: Op[] = []
  let activeTurn: { face: Face, from: number, to: number, start: number, duration: number } | null = null
  let activeReorient: { start: number, duration: number, from: THREE.Quaternion, rootFrom: THREE.Quaternion } | null = null
  let checkFrom: string | null = null // model before a run of turns, for the mismatch check
  let checkMoves: string[] = []

  function startTurn(op: Extract<Op, { k: 'turn' }>) {
    const m = parseMove(op.move)
    if (!m || 'xyz'.includes(m.base)) return
    const face = m.base as Face
    const to = moveAngle(m)
    let from = 0
    if (preview && preview.move === op.move && attachedFace === face) {
      from = previewAngle // continue the demo turn where it is
    } else {
      attachLayer(face)
    }
    stopPreviewVisuals()
    if (checkFrom === null) { checkFrom = model; checkMoves = [] }
    checkMoves.push(op.move)
    const queued = ops.filter(o => o.k === 'turn').length
    const base = Math.abs(to) > 2 ? 440 : 300
    activeTurn = { face, from, to, start: performance.now(), duration: (reduceMotion ? 120 : base * Math.max(0.35, 1 - queued * 0.18)) * (1 - Math.abs(from / to) * 0.6) }
    if (op.error) flashError(face)
  }

  // wrong move: a red halo around the layer that was turned, and a small shake
  const haloGeo = new THREE.TorusGeometry(2.25, 0.03, 8, 120)
  const haloMat = new THREE.MeshBasicMaterial({ color: ERROR_HEX, transparent: true, opacity: 0, depthWrite: false })
  const halo = new THREE.Mesh(haloGeo, haloMat)
  halo.visible = false
  cube.add(halo)
  let shake: { start: number } | null = null
  function flashError(face: Face) {
    const n = new THREE.Vector3(...NORMALS[face])
    halo.quaternion.setFromUnitVectors(Z, n)
    halo.position.copy(n)
    halo.visible = true
    tween(1100, (t) => {
      haloMat.opacity = t < 0.15 ? t / 0.15 : 1 - ease.outCubic((t - 0.15) / 0.85)
      halo.scale.setScalar(0.94 + 0.1 * ease.outCubic(t))
    }, 0, () => { halo.visible = false })
    if (!reduceMotion) shake = { start: performance.now() }
  }

  function finishTurn() {
    detachLayer()
    activeTurn = null
    paintNow(applyMoves(model, checkMoves[checkMoves.length - 1]!))
  }

  function runOp(op: Op) {
    if (op.k === 'turn') return startTurn(op)
    if (op.k === 'preview') return setPreviewNow(op.move, op.kind)
    if (op.k === 'fn') return op.fn()
    if (op.k === 'sync') {
      if (checkFrom !== null) {
        const expected = applyMoves(checkFrom, checkMoves)
        if (!expected.includes('?') && expected !== op.state) {
          console.warn('[cubevision] animated moves did not land on display_state — repainting', { moves: checkMoves, expected, got: op.state })
        }
        checkFrom = null; checkMoves = []
      }
      syncNow(op.state, op.reveal)
      return
    }
    // reorient: paint the solving-frame state, counter-rotated so nothing visibly jumps,
    // then ease the cube (and the presentation root) home.
    const q = rotationQuat(op.rotation)
    const expected = model.includes('?') ? null : applyMoves(model, op.rotation)
    if (expected !== op.state) {
      if (expected) console.warn('[cubevision] rotation_from_scan does not map the scan onto display_state', op.rotation)
      syncNow(op.state, false)
      motion = 'solving'
      return
    }
    paintNow(op.state)
    cube.quaternion.copy(q).invert()
    activeReorient = { start: performance.now(), duration: reduceMotion ? 10 : 1500, from: cube.quaternion.clone(), rootFrom: root.quaternion.clone() }
    motion = 'reorienting'
  }

  // ---------------------------------------------------------------- move preview
  let preview: { move: string, face: Face, angle: number, kind: 'plan' | 'undo', t0: number } | null = null
  let previewAngle = 0
  let holdUntil = 0
  const arrow = new THREE.Group()
  arrow.renderOrder = 10
  cube.add(arrow)
  const arrowMat = new THREE.MeshBasicMaterial({ color: PLAN_HEX, transparent: true, opacity: 0, depthTest: false, depthWrite: false })
  const arrowEdge = new THREE.MeshBasicMaterial({ color: 0x0a0a0c, transparent: true, opacity: 0, depthTest: false, depthWrite: false })
  let arrowOpacity = 0
  const disposables: THREE.BufferGeometry[] = []

  function buildArrow(face: Face, angle: number) {
    for (const g of disposables) g.dispose()
    disposables.length = 0
    arrow.clear()
    const n = new THREE.Vector3(...NORMALS[face])
    // R and F (facing the viewer, seen near-frontally) get an arc just above their surface;
    // every other layer gets an arc wrapped around it on the side facing the viewer.
    const towardViewer = face === 'R' || face === 'F'
    const radius = towardViewer ? 1.02 : 2.28
    const offset = towardViewer ? 1.62 : 1
    // in-plane basis
    const ref = Math.abs(n.y) > 0.9 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(0, 1, 0)
    const a = new THREE.Vector3().crossVectors(ref, n).normalize()
    const b = new THREE.Vector3().crossVectors(n, a).normalize()
    // rotating by `angle` about n: direction of travel is sign(angle) in the (a, b) plane
    const dir = Math.sign(angle)
    const sweep = Math.abs(angle) > 2 ? Math.PI * 1.15 : Math.PI * 0.62
    // centre the arc on the side nearest the viewer, so it reads side-on, never end-on
    const v = HOME_DIR.clone().projectOnPlane(n)
    const mid = Math.atan2(v.dot(b), v.dot(a))
    const start = mid - dir * sweep / 2
    const pts: THREE.Vector3[] = []
    const steps = 48
    for (let i = 0; i <= steps; i++) {
      const th = start + dir * sweep * (i / steps)
      pts.push(n.clone().multiplyScalar(offset).addScaledVector(a, Math.cos(th) * radius).addScaledVector(b, Math.sin(th) * radius))
    }
    const curve = new THREE.CatmullRomCurve3(pts)
    const tubeR = towardViewer ? 0.05 : 0.06
    const tube = new THREE.TubeGeometry(curve, 64, tubeR, 10, false)
    const edgeTube = new THREE.TubeGeometry(curve, 64, tubeR * 1.9, 10, false)
    const end = pts[pts.length - 1]!, prev = pts[pts.length - 3]!
    const tangent = end.clone().sub(prev).normalize()
    const headLen = towardViewer ? 0.34 : 0.4
    const head = new THREE.ConeGeometry(tubeR * 3.4, headLen, 20)
    const edgeHead = new THREE.ConeGeometry(tubeR * 3.4 + 0.05, headLen + 0.1, 20)
    disposables.push(tube, edgeTube, head, edgeHead)
    const place = (m: THREE.Mesh) => {
      m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tangent)
      m.position.copy(end).addScaledVector(tangent, headLen / 2 - 0.02)
    }
    const edgeT = new THREE.Mesh(edgeTube, arrowEdge), edgeH = new THREE.Mesh(edgeHead, arrowEdge)
    const mainT = new THREE.Mesh(tube, arrowMat), mainH = new THREE.Mesh(head, arrowMat)
    place(edgeH); place(mainH)
    edgeT.renderOrder = edgeH.renderOrder = 10
    mainT.renderOrder = mainH.renderOrder = 11
    arrow.add(edgeT, edgeH, mainT, mainH)
  }

  function setPreviewNow(move: string | null, kind: 'plan' | 'undo' = 'plan') {
    const m = move ? parseMove(move) : null
    if (!m || 'xyz'.includes(m.base)) {
      if (preview && !activeTurn) detachLayer()
      preview = null
      stopPreviewVisuals()
      return
    }
    if (preview && preview.move === move && preview.kind === kind) return
    if (preview && !activeTurn) detachLayer()
    const face = m.base as Face
    preview = { move: move!, face, angle: moveAngle(m), kind, t0: Math.max(performance.now() + 250, holdUntil + 150) }
    previewAngle = 0
    arrowMat.color.set(kind === 'undo' ? UNDO_HEX : PLAN_HEX)
    buildArrow(face, preview.angle)
  }

  function stopPreviewVisuals() {
    for (const s of stickers) s.dimTarget = 1
  }

  // turn -> hold -> ease back -> rest
  const CYCLE = { turn: 700, hold: 500, back: 520, rest: 650 }
  const CYCLE_LEN = CYCLE.turn + CYCLE.hold + CYCLE.back + CYCLE.rest
  function stepPreview(now: number) {
    const p = preview!
    if (now < holdUntil) { arrowOpacity = 0; p.t0 = Math.max(p.t0, holdUntil + 150); if (attachedFace) setPivot(attachedFace, 0); previewAngle = 0; return }
    attachLayer(p.face)
    const layer = new Set(layerStickers(p.face))
    // light dim only: a heavy one turns yellow olive and white grey, and colour is the whole point
    stickers.forEach((s, i) => { if (!highlightUntil) s.dimTarget = layer.has(i) ? 1 : PREVIEW_DIM })
    arrowOpacity = 1
    if (reduceMotion) { previewAngle = 0; setPivot(p.face, 0); return }
    const t = Math.max(0, now - p.t0) % CYCLE_LEN
    let f: number
    if (t < CYCLE.turn) f = ease.inOut(t / CYCLE.turn)
    else if (t < CYCLE.turn + CYCLE.hold) f = 1
    else if (t < CYCLE.turn + CYCLE.hold + CYCLE.back) f = 1 - ease.inOutSine((t - CYCLE.turn - CYCLE.hold) / CYCLE.back)
    else f = 0
    if (now < p.t0) f = 0
    previewAngle = p.angle * f
    setPivot(p.face, previewAngle)
  }

  // ---------------------------------------------------------------- highlight
  let highlightUntil = 0
  function highlight(indices: number[]) {
    const set = new Set(indices.filter(i => i >= 0 && i < 54))
    if (!set.size) return
    const now = performance.now()
    highlightUntil = now + 1900
    holdUntil = now + 1300
    stickers.forEach((s, i) => {
      s.dimTarget = set.has(i) ? 1 : HIGHLIGHT_DIM
      if (!set.has(i)) return
      tween(1700, (t) => { s.glow = 0.55 * Math.sin(Math.PI * Math.min(1, t * 2)) ** 2 + 0.2 * Math.sin(Math.PI * t) }, (i % 9) * 18)
    })
    if (!reduceMotion) nod = { start: now, duration: 900 }
    // tilt what was solved toward the viewer (the white cross sits on the bottom)
    const avg = new THREE.Vector3()
    for (const i of set) avg.add(new THREE.Vector3(...STICKERS[i]!.normal))
    if (avg.lengthSq() > 0.25 && !reduceMotion) {
      avg.normalize()
      if (avg.dot(HOME_DIR) < 0.55) {
        const to = avg.clone().add(HOME_DIR.clone().multiplyScalar(1.7)).normalize()
        reveal = { q: new THREE.Quaternion().setFromUnitVectors(avg, to), start: now, duration: 2000 }
        holdUntil = now + 2000
        highlightUntil = now + 2100
      }
    }
  }
  let nod: { start: number, duration: number } | null = null
  let reveal: { q: THREE.Quaternion, start: number, duration: number } | null = null

  // ---------------------------------------------------------------- presentation motion
  let motion: 'scanning' | 'reorienting' | 'solving' | 'solved' = 'scanning'
  let spin = 0
  function setMode(mode: CubeMode) {
    if (motion === 'reorienting') return
    if (mode === 'solved' && motion !== 'solved') spinStart = performance.now()
    motion = mode
  }
  let spinStart = 0
  const WORLD_Y = new THREE.Vector3(0, 1, 0), WORLD_X = new THREE.Vector3(1, 0, 0)
  const tmpQ = new THREE.Quaternion(), tmpQ2 = new THREE.Quaternion()

  function stepMotion(now: number, dt: number) {
    if (activeReorient) {
      const r = activeReorient
      const t = Math.min(1, (now - r.start) / r.duration)
      const e = ease.inOut(t)
      cube.quaternion.slerpQuaternions(r.from, tmpQ.identity(), e)
      root.quaternion.slerpQuaternions(r.rootFrom, tmpQ2.identity(), ease.outCubic(t))
      if (t >= 1) { activeReorient = null; cube.quaternion.identity(); root.quaternion.identity(); motion = 'solving'; spin = 0 }
      return
    }
    if (motion === 'scanning') {
      if (!reduceMotion) spin += dt * 0.32
      const tilt = reduceMotion ? 0 : Math.sin(spin * 0.55) * 0.32
      tmpQ.setFromAxisAngle(WORLD_Y, spin).premultiply(tmpQ2.setFromAxisAngle(WORLD_X, tilt))
      root.quaternion.slerp(tmpQ, 1 - Math.exp(-dt * 4))
    } else if (motion === 'solved') {
      const t = (now - spinStart) / 2400
      const lap = t < 1 ? ease.outCubic(t) * Math.PI * 2 : Math.PI * 2 + (reduceMotion ? 0 : (t - 1) * 0.6)
      tmpQ.setFromAxisAngle(WORLD_Y, reduceMotion ? 0 : lap)
      root.quaternion.slerp(tmpQ, t < 1 ? 1 : 1 - Math.exp(-dt * 6))
      if (t < 1) root.quaternion.copy(tmpQ)
    } else {
      spin = 0
      tmpQ.identity()
      if (reveal) {
        const t = (now - reveal.start) / reveal.duration
        if (t >= 1) reveal = null
        else {
          // ease in, hold, ease out
          const w = t < 0.3 ? ease.inOut(t / 0.3) : t > 0.72 ? 1 - ease.inOut((t - 0.72) / 0.28) : 1
          tmpQ.slerp(reveal.q, w)
          root.quaternion.copy(tmpQ)
        }
      }
      if (!reveal) root.quaternion.slerp(tmpQ, 1 - Math.exp(-dt * 4))
      if (shake) {
        const t = (now - shake.start) / 480
        if (t >= 1) shake = null
        else root.quaternion.multiply(tmpQ2.setFromAxisAngle(WORLD_Y, 0.045 * Math.sin(t * Math.PI * 5) * (1 - t)))
      }
    }
    // step-done nod
    if (nod) {
      const t = (now - nod.start) / nod.duration
      if (t >= 1) { nod = null; root.scale.setScalar(1); root.position.y = 0 }
      else {
        const k = Math.sin(Math.PI * t)
        root.scale.setScalar(1 + 0.05 * k)
        root.position.y = 0.12 * k
      }
    }
  }

  // ---------------------------------------------------------------- render loop
  let lastW = 0, lastH = 0
  function resize() {
    const w = container.clientWidth, h = container.clientHeight
    if (!w || !h || (w === lastW && h === lastH)) return
    lastW = w; lastH = h
    renderer.setSize(w, h, false)
    camera.aspect = w / h
    applyFrame()
  }
  // The cube is fitted into a free rectangle of the viewport (insets in px from the page:
  // below the top bar, above the caption, beside the solved card).
  type Insets = { top: number, right: number, bottom: number, left: number }
  const insets: Insets = { top: 80, right: 0, bottom: 200, left: 0 }
  const frameTarget: Insets = { ...insets }
  let frameInit = false
  function applyFrame() {
    if (!lastW || !lastH) return
    const W = lastW, H = lastH
    const rw = Math.max(80, W - insets.left - insets.right), rh = Math.max(80, H - insets.top - insets.bottom)
    const px = Math.min(0.5 * Math.min(rw, rh) * 0.8, W > H ? 0.26 * H : 0.4 * W) // target half-size in px
    const tanV = Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2)
    homeDist = 2.35 * (H / 2) / (px * tanV)
    camera.position.setLength(homeDist)
    const cx = insets.left + rw / 2, cy = insets.top + rh / 2
    camera.setViewOffset(W, H, -(cx - W / 2), -(cy - H / 2), W, H)
    camera.updateProjectionMatrix()
  }
  function setFrame(f: Insets) {
    Object.assign(frameTarget, f)
    if (!frameInit || reduceMotion) { Object.assign(insets, f); frameInit = true; applyFrame() }
  }

  // Invariant: once idle, what is painted must be exactly the latest display_state.
  let target: string | null = null
  let lastCheck = 0
  function checkInvariant(now: number) {
    if (target === null || now - lastCheck < 500) return
    lastCheck = now
    if (ops.length || activeTurn || activeReorient) return
    if (stickers.some(s => s.anim && !s.anim.dead && tweens.includes(s.anim))) return
    const bad: number[] = []
    for (let i = 0; i < 54; i++) {
      const c = target[i] ?? '?'
      if (model[i] !== c || stickers[i]!.color.getHex() !== new THREE.Color(hexOf(c)).getHex()) bad.push(i)
    }
    if (bad.length) {
      if (import.meta.dev) console.warn('[cubevision] painted cube != display_state, repainting', bad)
      paintNow(target)
    }
  }

  let last = performance.now(), raf = 0
  const homePos = new THREE.Vector3()
  function frame(now: number) {
    const dt = Math.min(0.05, (now - last) / 1000)
    last = now
    resize()
    const live: Tween[] = []
    for (const tw of tweens) {
      if (tw.dead) continue
      if (now < tw.start) { live.push(tw); continue }
      const t = Math.min(1, (now - tw.start) / tw.duration)
      tw.update(t)
      if (t >= 1) tw.done?.()
      else live.push(tw)
    }
    tweens = live

    // ops: turns / syncs / reorientation, strictly in order
    if (activeTurn) {
      const a = activeTurn
      const t = Math.min(1, (now - a.start) / a.duration)
      setPivot(a.face, a.from + (a.to - a.from) * (a.from ? ease.outCubic(t) : ease.inOut(t)))
      if (t >= 1) finishTurn()
    }
    while (!activeTurn && !activeReorient && ops.length) runOp(ops.shift()!)
    if (!activeTurn && !activeReorient && preview) stepPreview(now)
    else if (!activeTurn && !preview && !highlightUntil) stopPreviewVisuals()
    if (!preview || activeTurn || activeReorient) arrowOpacity = 0

    if (highlightUntil && now > highlightUntil) { highlightUntil = 0; stopPreviewVisuals() }

    const ao = arrowMat.opacity + (arrowOpacity - arrowMat.opacity) * (1 - Math.exp(-dt * (arrowOpacity ? 10 : 22)))
    arrowMat.opacity = ao
    arrowEdge.opacity = ao * 0.55
    arrow.visible = ao > 0.01

    for (const s of stickers) {
      s.dim += (s.dimTarget - s.dim) * (1 - Math.exp(-dt * 9))
      s.mat.color.copy(s.color).multiplyScalar(s.dim)
      s.mat.emissive.copy(s.color).multiplyScalar(s.glow)
      s.mesh.scale.setScalar(s.scale)
    }

    stepMotion(now, dt)
    checkInvariant(now)
    let moved = 0
    for (const key of ['top', 'right', 'bottom', 'left'] as const) {
      const d = frameTarget[key] - insets[key]
      if (Math.abs(d) > 0.3) { insets[key] += d * (1 - Math.exp(-dt * 5)); moved++ } else insets[key] = frameTarget[key]
    }
    if (moved) applyFrame()

    if (!dragging && now > returnAt) {
      homePos.copy(HOME_DIR).multiplyScalar(homeDist)
      camera.position.lerp(homePos, 1 - Math.exp(-dt * 3.5))
      if (camera.position.distanceTo(homePos) < 0.002) returnAt = Infinity
    }
    controls.update()
    renderer.render(scene, camera)
    raf = requestAnimationFrame(frame)
  }
  raf = requestAnimationFrame(frame)

  return {
    reset(state) {
      ops = []
      tweens = []
      if (activeTurn) { detachLayer(); activeTurn = null }
      activeReorient = null
      // a reset mid-reorient or mid-halo would otherwise freeze them (tweens were just dropped)
      if (motion === 'reorienting') { motion = 'solving'; root.quaternion.identity() }
      halo.visible = false
      checkFrom = null; checkMoves = []
      cube.quaternion.identity()
      paintNow(state)
      target = state
    },
    sync(state, opts) { target = state; ops.push({ k: 'sync', state, reveal: opts?.reveal ?? true }) },
    turns(moves, opts) { for (const move of moves) ops.push({ k: 'turn', move, error: !!opts?.error }) },
    reorient(rotation, state) { ops.push({ k: 'reorient', rotation, state }) },
    setPreview(move, kind = 'plan') { ops.push({ k: 'preview', move, kind }) },
    highlight(indices) { ops.push({ k: 'fn', fn: () => highlight(indices) }) },
    then(fn) { ops.push({ k: 'fn', fn }) },
    setMode,
    setFrame,
    dispose() {
      cancelAnimationFrame(raf)
      controls.dispose()
      stickers.forEach(s => s.mat.dispose())
      for (const g of disposables) g.dispose()
      arrowMat.dispose(); arrowEdge.dispose()
      tileGeo.dispose(); bodyGeo.dispose(); bodyMat.dispose(); haloGeo.dispose(); haloMat.dispose()
      shadow.geometry.dispose(); (shadow.material as THREE.Material).dispose(); shadowTex.dispose()
      scene.environment?.dispose(); pmrem.dispose()
      renderer.dispose()
      canvas.remove()
    },
  }
}
