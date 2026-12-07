import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'

// The live scanned cube, ported from the backend dashboard (backend/cubevision/static/index.html).
// Framework-free: give it a container, feed it backend snapshots with setSnapshot(), and
// call dispose() on teardown. Stickers pop in as the vision model reads them, the cube spins
// when the scan completes, and layers physically turn as the coach counts moves done.

// Same convention as backend/cubevision/cube.py: +x = R, +y = U, +z = F; facelet string is
// URFDLB, each face row-major as seen in the standard net.
const FACES = 'URFDLB'
type Face = 'U' | 'R' | 'F' | 'D' | 'L' | 'B'
type V3 = [number, number, number]
const NORMALS: Record<Face, V3> = { U: [0, 1, 0], R: [1, 0, 0], F: [0, 0, 1], D: [0, -1, 0], L: [-1, 0, 0], B: [0, 0, -1] }
const UP_NEIGHBOUR: Record<Face, Face> = { U: 'B', D: 'F', F: 'U', R: 'U', B: 'U', L: 'U' }
const COLOR_NAMES: Record<string, string> = { W: 'white', Y: 'yellow', R: 'red', O: 'orange', G: 'green', B: 'blue' }
const COLORS: Record<string, number> = { W: 0xf5f5f0, Y: 0xffd500, R: 0xc8102e, O: 0xff6a13, G: 0x009b48, B: 0x0046ad }
const UNKNOWN = new THREE.Color(0x3a3d46)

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
const STICKERS: { face: Face, pos: V3, normal: V3 }[] = []
for (const [fi, face] of ([...FACES] as Face[]).entries()) {
  const n = NORMALS[face]
  for (const a of [-1, 0, 1]) for (const b of [-1, 0, 1]) {
    const p: V3 = n[0] ? [n[0], a, b] : n[1] ? [a, n[1], b] : [a, b, n[2]]
    const [r, c] = rowCol(face, p)
    STICKERS[fi * 9 + r * 3 + c] = { face, pos: p, normal: n }
  }
}

const ease = {
  outBack: (t: number) => { const c = 1.9; return 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2 },
  outCubic: (t: number) => 1 - (1 - t) ** 3,
  inOut: (t: number) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2),
}

export interface CubeStatus {
  label: string      // "Reading stickers…", "Cube complete ✓", "Solved ✓"
  done: boolean
  count: string      // "23 / 54 stickers read", "Move 4 / 52"
  progress: number   // 0..1 stickers read
  face: string | null // "Scanning red face"
}

export interface LiveCube {
  setSnapshot(s: any): void
  dispose(): void
}

export function createLiveCube(container: HTMLElement, onStatus: (s: CubeStatus) => void): LiveCube {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
  renderer.setClearColor(0x000000, 0) // transparent: the shape's background shows through
  // Neutral tone mapping keeps the sticker colours true (ACES washes them out).
  renderer.toneMapping = THREE.NeutralToneMapping
  const canvas = renderer.domElement
  canvas.style.cssText = 'display:block;width:100%;height:100%;touch-action:none'
  container.prepend(canvas)

  const scene = new THREE.Scene()
  const pmrem = new THREE.PMREMGenerator(renderer)
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture
  scene.environmentIntensity = 0.45
  scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 0.6))
  const key = new THREE.DirectionalLight(0xffffff, 1.4)
  key.position.set(4, 7, 5)
  scene.add(key)

  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100)
  camera.position.set(5.6, 4.5, 7.2).multiplyScalar(1.12)
  const controls = new OrbitControls(camera, canvas)
  controls.enableDamping = true
  controls.enablePan = false
  controls.enableZoom = false // don't hijack page scroll
  const cube = new THREE.Group()
  scene.add(cube)

  const bodyMat = new THREE.MeshStandardMaterial({ color: 0x101114, roughness: 0.55, metalness: 0.1 })
  const bodyGeo = new RoundedBoxGeometry(0.97, 0.97, 0.97, 4, 0.09)
  type Piece = { mesh: THREE.Mesh, coord: V3, homePos?: THREE.Vector3, homeQuat?: THREE.Quaternion }
  const pieces: Piece[] = []
  for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) for (const z of [-1, 0, 1]) {
    if (!x && !y && !z) continue
    const m = new THREE.Mesh(bodyGeo, bodyMat)
    m.position.set(x, y, z)
    cube.add(m)
    pieces.push({ mesh: m, coord: [x, y, z] })
  }

  function roundedSquare(size: number, r: number) {
    const s = size / 2, shape = new THREE.Shape()
    shape.moveTo(-s + r, -s)
    shape.lineTo(s - r, -s); shape.quadraticCurveTo(s, -s, s, -s + r)
    shape.lineTo(s, s - r); shape.quadraticCurveTo(s, s, s - r, s)
    shape.lineTo(-s + r, s); shape.quadraticCurveTo(-s, s, -s, s - r)
    shape.lineTo(-s, -s + r); shape.quadraticCurveTo(-s, -s, -s + r, -s)
    return new THREE.ShapeGeometry(shape, 6)
  }
  const stickerGeo = roundedSquare(0.8, 0.12)
  const Z = new THREE.Vector3(0, 0, 1)
  const stickers = STICKERS.map(({ pos, normal }) => {
    const mat = new THREE.MeshStandardMaterial({
      color: UNKNOWN.clone(), roughness: 0.32, metalness: 0, emissive: new THREE.Color(0),
      polygonOffset: true, polygonOffsetFactor: -1,
    })
    const mesh = new THREE.Mesh(stickerGeo, mat)
    const n = new THREE.Vector3(...normal)
    mesh.position.set(...pos).addScaledVector(n, 0.488)
    mesh.quaternion.setFromUnitVectors(Z, n)
    mesh.scale.setScalar(0.92)
    cube.add(mesh)
    pieces.push({ mesh, coord: pos })
    return mesh
  })
  for (const p of pieces) { p.homePos = p.mesh.position.clone(); p.homeQuat = p.mesh.quaternion.clone() }
  const mat = (i: number) => stickers[i]!.material as THREE.MeshStandardMaterial

  // ---------------------------------------------------------------- tweens
  type Tween = { start: number, duration: number, onUpdate: (t: number) => void, onDone?: () => void }
  const tweens: Tween[] = []
  const tween = (duration: number, onUpdate: Tween['onUpdate'], delay = 0, onDone?: () => void) =>
    tweens.push({ start: performance.now() + delay, duration, onUpdate, onDone })

  function revealSticker(i: number, hex: number, delay: number) {
    const target = new THREE.Color(hex)
    tween(520, (t) => {
      mat(i).color.copy(target)
      stickers[i]!.scale.setScalar(0.25 + 0.75 * ease.outBack(t))
      mat(i).emissive.copy(target).multiplyScalar((1 - t) * 0.55)
    }, delay)
  }
  function recolorSticker(i: number, hex: number) {
    const from = mat(i).color.clone(), to = new THREE.Color(hex)
    tween(320, t => mat(i).color.lerpColors(from, to, ease.outCubic(t)))
  }
  function hideSticker(i: number) {
    mat(i).color.copy(UNKNOWN)
    mat(i).emissive.setRGB(0, 0, 0)
    stickers[i]!.scale.setScalar(0.92)
  }
  function paintState(state: string) {
    for (let i = 0; i < 54; i++) {
      const c = state[i]!
      if (c === '?') { hideSticker(i); continue }
      mat(i).color.set(COLORS[c] ?? 0x888888)
      mat(i).emissive.setRGB(0, 0, 0)
      stickers[i]!.scale.setScalar(1)
    }
  }

  // ---------------------------------------------------------------- layer turns
  // Rotate the 9 pieces of a layer, then snap them home and repaint from the new state.
  // "R" is clockwise looking at the R face (-90 deg about its normal), as in cube.py.
  type Turn = { face: Face, angle: number } | { state: string }
  const turnQueue: Turn[] = []
  let active: { axis: THREE.Vector3, angle: number, layer: Piece[], start: number, duration: number } | null = null
  const pivot = new THREE.Group()
  cube.add(pivot)

  function startTurn(face: Face, angle: number, speedup: number) {
    const n = NORMALS[face]
    const k = n.findIndex(v => v !== 0)
    const layer = pieces.filter(p => p.coord[k] === n[k])
    pivot.quaternion.identity()
    for (const p of layer) pivot.attach(p.mesh)
    const quarter = Math.abs(angle) < Math.PI * 0.75
    active = { axis: new THREE.Vector3(...n), angle, layer, start: performance.now(), duration: (quarter ? 300 : 440) / speedup }
  }
  function finishTurn() {
    for (const p of active!.layer) {
      cube.attach(p.mesh)
      p.mesh.position.copy(p.homePos!)
      p.mesh.quaternion.copy(p.homeQuat!)
    }
    pivot.quaternion.identity()
    active = null
  }
  function stepTurns(now: number) {
    if (active) {
      const t = Math.min(1, (now - active.start) / active.duration)
      pivot.quaternion.setFromAxisAngle(active.axis, active.angle * ease.inOut(t))
      if (t < 1) return
      finishTurn()
    }
    while (turnQueue.length && !active) {
      const next = turnQueue.shift()!
      if ('state' in next) { paintState(next.state); shown = next.state; continue }
      startTurn(next.face, next.angle, 1 + turnQueue.filter(q => 'face' in q).length * 0.35)
    }
  }
  function queueMoves(moves: string[], solution: any, display: string) {
    // Moves are in the coach's solving orientation; find each face by its centre colour.
    const startCentre = (f: string) => solution.start_state[FACES.indexOf(f) * 9 + 4]
    const displayFace = (colour: string) => ([...FACES] as Face[]).find((_, fi) => display[fi * 9 + 4] === colour)
    for (const m of moves) {
      const face = displayFace(startCentre(m[0]!))
      if (!face) continue
      const angle = m.endsWith('2') ? -Math.PI : m.endsWith('\'') ? Math.PI / 2 : -Math.PI / 2
      turnQueue.push({ face, angle })
    }
    turnQueue.push({ state: display })
  }

  // ---------------------------------------------------------------- celebration
  const burstObjs = new Set<THREE.Object3D>()
  function burst() {
    const N = 220, pos = new Float32Array(N * 3), cols = new Float32Array(N * 3), vel: THREE.Vector3[] = []
    const palette = Object.values(COLORS).map(c => new THREE.Color(c))
    for (let i = 0; i < N; i++) {
      vel.push(new THREE.Vector3().randomDirection().multiplyScalar(2.5 + Math.random() * 3.5))
      const c = palette[i % palette.length]!
      cols.set([c.r, c.g, c.b], i * 3)
    }
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3))
    geo.setAttribute('color', new THREE.BufferAttribute(cols, 3))
    const pm = new THREE.PointsMaterial({ size: 0.09, vertexColors: true, transparent: true, depthWrite: false })
    const pts = new THREE.Points(geo, pm)
    scene.add(pts)
    burstObjs.add(pts)
    tween(1600, (t) => {
      const d = ease.outCubic(t)
      for (let i = 0; i < N; i++) {
        pos[i * 3] = vel[i]!.x * d; pos[i * 3 + 1] = vel[i]!.y * d - t * t * 1.2; pos[i * 3 + 2] = vel[i]!.z * d
      }
      geo.attributes.position!.needsUpdate = true
      pm.opacity = 1 - t
    }, 150, () => { scene.remove(pts); burstObjs.delete(pts); geo.dispose(); pm.dispose() })
  }

  // modes: idle (slow auto-rotate) | focus (turn the face being scanned toward you) | celebrate
  let mode: 'idle' | 'focus' | 'celebrate' = 'idle'
  let focusQ = new THREE.Quaternion(), lastFocusAt = 0
  let celebrate: { start: number, base: THREE.Quaternion } | null = null
  const WORLD_Y = new THREE.Vector3(0, 1, 0)

  function faceTowardCamera(face: Face) {
    const n = new THREE.Vector3(...NORMALS[face])
    const u = new THREE.Vector3(...NORMALS[UP_NEIGHBOUR[face]])
    const local = new THREE.Matrix4().makeBasis(new THREE.Vector3().crossVectors(u, n), u, n)
    const view = camera.position.clone().normalize()
    const up = camera.up.clone().projectOnPlane(view).normalize()
    const right = new THREE.Vector3().crossVectors(up, view).normalize()
    view.applyAxisAngle(up, 0.55).applyAxisAngle(right, 0.4).normalize() // keep it reading as 3D
    const world = new THREE.Matrix4().makeBasis(new THREE.Vector3().crossVectors(up, view), up, view)
    return new THREE.Quaternion().setFromRotationMatrix(world.multiply(local.transpose()))
  }

  // ---------------------------------------------------------------- snapshots
  const status: CubeStatus = { label: 'Waiting for the camera…', done: false, count: '0 / 54 stickers read', progress: 0, face: null }
  const emit = (patch: Partial<CubeStatus>) => { Object.assign(status, patch); onStatus({ ...status }) }
  let shown = '?'.repeat(54), wasScanning = false, first = true
  let lastMoveIndex: number | null = null, lastSolutionKey: string | null = null
  const timers = new Set<ReturnType<typeof setTimeout>>()

  function setSnapshot(s: any) {
    const state: string = s.display_state || '?'.repeat(54)

    // Solving: if the coach advanced along the plan, physically turn the layers.
    const solKey = s.solution ? s.solution.start_state : null
    if (s.phase !== 'scanning' && s.solution && solKey === lastSolutionKey && lastMoveIndex !== null
      && s.move_index > lastMoveIndex && !first) {
      const flat: string[] = s.solution.steps.flatMap((st: any) => st.moves)
      queueMoves(flat.slice(lastMoveIndex, s.move_index), s.solution, state)
      lastMoveIndex = s.move_index
      emit(s.phase === 'solved'
        ? { label: 'Solved ✓', done: true, count: 'Solved · 54 / 54' }
        : { count: `Move ${s.move_index} / ${flat.length}` })
      wasScanning = false
      return
    }
    lastSolutionKey = solKey
    lastMoveIndex = s.solution ? s.move_index : null
    if (turnQueue.length || active) { // state jumped (re-plan / reset): drop pending animation
      turnQueue.length = 0
      if (active) finishTurn()
    }

    const known = [...state].filter(c => c !== '?').length
    const scanning = s.phase === 'scanning'
    emit({
      progress: known / 54,
      count: scanning ? `${known} / 54 stickers read` : `${s.phase === 'solved' ? 'Solved' : 'Scanned'} · 54 / 54`,
    })

    // reveal / recolour stickers with a small stagger so they arrive bit by bit
    let delay = 0
    const changed = new Map<Face, number>()
    for (let i = 0; i < 54; i++) {
      const was = shown[i], now = state[i]!
      if (was === now) continue
      const hex = COLORS[now] ?? 0x888888
      if (now === '?') hideSticker(i)
      else if (first) { mat(i).color.set(hex); stickers[i]!.scale.setScalar(1) }
      else if (was === '?') { revealSticker(i, hex, delay); delay += 45 }
      else recolorSticker(i, hex)
      const f = STICKERS[i]!.face
      changed.set(f, (changed.get(f) || 0) + 1)
    }
    shown = state

    if (scanning) {
      emit({ label: known ? 'Reading stickers from the camera…' : 'Waiting for the camera…', done: false })
      if (changed.size && known < 54 && !first) {
        const busiest = [...changed.entries()].sort((a, b) => b[1] - a[1])[0]![0]
        const centre = state[FACES.indexOf(busiest) * 9 + 4]!
        emit({ face: `Scanning ${COLOR_NAMES[centre] ?? ''} face` })
        focusQ = faceTowardCamera(busiest)
        mode = 'focus'
        lastFocusAt = performance.now()
      }
    } else {
      emit({ face: null })
      if (wasScanning && !first) {
        const t = setTimeout(() => {
          timers.delete(t)
          celebrate = { start: performance.now(), base: cube.quaternion.clone() }
          mode = 'celebrate'
          burst()
          emit({ label: 'Cube complete ✓', done: true })
        }, delay + 250)
        timers.add(t)
      } else if (!celebrate) {
        emit({ label: s.phase === 'solved' ? 'Solved ✓' : 'Cube complete ✓', done: true })
      }
    }
    wasScanning = scanning
    first = false
  }

  // ---------------------------------------------------------------- render loop
  function resize() {
    const w = container.clientWidth, h = container.clientHeight
    const pr = renderer.getPixelRatio()
    if (w && h && (canvas.width !== Math.floor(w * pr) || canvas.height !== Math.floor(h * pr))) {
      renderer.setSize(w, h, false)
      camera.aspect = w / h
      // keep the whole cube in view in narrow panels
      camera.fov = w / h < 1 ? 30 / Math.max(0.55, w / h) : 30
      camera.updateProjectionMatrix()
    }
  }
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches
  let last = performance.now(), raf = 0
  function frame(now: number) {
    const dt = Math.min(0.05, (now - last) / 1000)
    last = now
    resize()
    for (let i = tweens.length - 1; i >= 0; i--) {
      const tw = tweens[i]!
      if (now < tw.start) continue
      const t = Math.min(1, (now - tw.start) / tw.duration)
      tw.onUpdate(t)
      if (t >= 1) { tweens.splice(i, 1); tw.onDone?.() }
    }
    stepTurns(now)
    if (mode === 'celebrate' && celebrate) {
      const t = Math.min(1, (now - celebrate.start) / 2600)
      const q = new THREE.Quaternion().setFromAxisAngle(WORLD_Y, ease.outCubic(t) * Math.PI * 4)
        .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.sin(t * Math.PI) * 0.35))
      cube.quaternion.copy(q.multiply(celebrate.base))
      cube.scale.setScalar(1 + Math.sin(t * Math.PI) * 0.12)
      cube.position.y = Math.sin(t * Math.PI) * 0.25
      if (t >= 1) { mode = 'idle'; celebrate = null; cube.scale.setScalar(1); cube.position.y = 0 }
    } else if (mode === 'focus') {
      cube.quaternion.slerp(focusQ, 1 - Math.exp(-dt * 5))
      if (now - lastFocusAt > 1800) mode = 'idle'
    } else if (!reduceMotion) {
      cube.rotateOnWorldAxis(WORLD_Y, dt * (wasScanning ? 0.18 : 0.35))
    }
    controls.update()
    renderer.render(scene, camera)
    raf = requestAnimationFrame(frame)
  }
  raf = requestAnimationFrame(frame)
  onStatus({ ...status })

  return {
    setSnapshot,
    dispose() {
      cancelAnimationFrame(raf)
      timers.forEach(clearTimeout)
      controls.dispose()
      for (const o of burstObjs) scene.remove(o)
      stickers.forEach(s => (s.material as THREE.Material).dispose())
      stickerGeo.dispose(); bodyGeo.dispose(); bodyMat.dispose()
      scene.environment?.dispose(); pmrem.dispose()
      renderer.dispose()
      canvas.remove()
    },
  }
}
