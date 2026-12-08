// "Why am I doing this?" context for the solving screen (MoveContext.vue).
//
// Built only from the snapshot: the current step (phase, case, algorithm, slot) and where the
// user is inside it. Two voices: the Beginner method (settings.level = "2look") gets plain,
// friendly wording; Full CFOP gets the same ideas with the proper terms. Move notes appear
// only where a move has a clear purpose (a setup turn, opening / closing an F2L slot, a
// well-known trigger, lining the top up); other moves just keep the step-level "why".

export type Level = 'beginner' | 'cfop'

/** One step of the backend's solution (snapshot.solution.steps[i]). */
export interface SolutionStep {
  phase: string
  title: string
  alg?: string
  moves: string[]
  explanation?: string
  case?: string
  slot?: string
  learn_more?: string
}

export interface MoveContext {
  key: string          // changes when the text changes (for transitions)
  stage: string        // "White cross", "Pair 2 of 4", "Top face", …
  why: string          // why this whole step
  move?: { label: string, text: string } // why this move / pattern, when there is one
  more?: string        // a pointer for going further
}

const COLOUR_NAMES: Record<string, string> = { W: 'white', Y: 'yellow', R: 'red', O: 'orange', G: 'green', B: 'blue' }
const OPPOSITE: Record<string, string> = { W: 'Y', Y: 'W', R: 'O', O: 'R', G: 'B', B: 'G' }
const SLOT_NAMES: Record<string, string> = { FR: 'front-right', FL: 'front-left', BR: 'back-right', BL: 'back-left' }

const pick = (lvl: Level, beginner: string, cfop: string) => (lvl === 'beginner' ? beginner : cfop)

/** Quarter turns of a move: R = 1, R' = 3, R2 = 2. */
function quarters(m: string) { return m.endsWith('2') ? 2 : m.endsWith('\'') ? 3 : 1 }

/** "the orange side" for a face letter, from how the user is holding the cube. */
function sideName(face: string, o: Orientation | null | undefined) {
  if (!o) return `the ${face} side`
  const c: Record<string, string> = {
    U: o.top, D: o.bottom, F: o.front, R: o.right,
    B: OPPOSITE[o.front] ?? '', L: OPPOSITE[o.right] ?? '',
  }
  const name = COLOUR_NAMES[c[face] ?? '']
  return name ? `the ${name} side` : `the ${face} side`
}
type Orientation = { top: string, front: string, bottom: string, right: string }

// ---------------------------------------------------------------- well-known patterns
interface Pattern { seq: string[], label: string, beginner: string, cfop: string }
const PATTERNS: Pattern[] = [
  {
    seq: ['F', 'R', 'U', 'R\'', 'U\'', 'F\''], label: 'F … F\' sandwich',
    beginner: 'F at the start and F\' at the end are a pair: tip the front side forward, do the short middle part, then tip it back. Tipping it first is what lets the middle part flip the top edges, and tipping it back repairs everything underneath.',
    cfop: 'F (R U R\' U\') F\': a conjugate. The F setup makes the sexy move act on the top edges; F\' undoes the setup. The basic edge-orientation tool, and the start of many OLLs.',
  },
  {
    seq: ['R', 'U', 'R\'', 'U\''], label: 'R U R\' U\'',
    beginner: 'Right side up, top left, right side down, top back. This 4-move pattern (nicknamed the "sexy move") lifts a corner out and puts it back changed. It is the building block of most recipes, so it is worth getting fast at.',
    cfop: 'Sexy move (R U R\' U\'). The most common trigger: it cycles a few top pieces and reverses cleanly. Drill it as one fluid motion.',
  },
  {
    seq: ['L\'', 'U\'', 'L', 'U'], label: 'L\' U\' L U',
    beginner: 'The left-hand mirror of the "sexy move": left side up, top right, left side down, top back.',
    cfop: 'Left sexy move (L\' U\' L U), the mirror trigger.',
  },
  {
    seq: ['R\'', 'F', 'R', 'F\''], label: 'Sledgehammer',
    beginner: 'This 4-move pattern (the "sledgehammer") twists a corner and an edge together without touching the rest of the cube.',
    cfop: 'Sledgehammer (R\' F R F\'). It shows up in OLLs and some F2L cases.',
  },
  {
    seq: ['R', 'U', 'R\''], label: 'R U R\'',
    beginner: 'Right side up, top turn, right side down. Lifting the right side opens a gap, the top turn moves a piece into or out of it, and putting the side back closes it.',
    cfop: 'R U R\' insert trigger: open, move, close.',
  },
  {
    seq: ['R', 'U\'', 'R\''], label: 'R U\' R\'',
    beginner: 'Right side up, top the other way, right side down: the same open, move, close idea, with the top going the other direction.',
    cfop: 'R U\' R\' trigger.',
  },
]

/** The pattern covering move `i` of `moves` (longest first), if any. */
function patternAt(moves: string[], i: number) {
  for (const p of PATTERNS) {
    for (let s = Math.max(0, i - p.seq.length + 1); s <= i && s + p.seq.length <= moves.length; s++) {
      if (p.seq.every((m, k) => moves[s + k] === m)) return { p, start: s }
    }
  }
  return null
}

// ---------------------------------------------------------------- per phase
function crossContext(lvl: Level, step: SolutionStep, i: number, o: Orientation | null | undefined): MoveContext {
  const move = step.moves[i] ?? ''
  const why = pick(lvl,
    'You\'re making a white plus sign on the bottom. Each white edge also has a second colour, and that colour has to match the centre next to it. Centres never move, so they show where every piece belongs. Everything else gets built on top of this cross.',
    'Cross on D: four edges, each matched to its centre. Solving it on the bottom keeps it out of sight and leaves U free for spotting your first F2L pair. Aim to plan it during inspection, in 8 moves or fewer.')
  let note: MoveContext['move']
  if (move[0] === 'D') {
    note = { label: `${move} · turning the bottom`, text: pick(lvl,
      'Turning the bottom spins the white edges you\'ve already placed, lining them up with the right centres or making room for the next edge.',
      'D turns re-align placed cross edges relative to the centres; the cross only has to be correct relative to the centres at the end.') }
  } else if (move[0] === 'U') {
    note = { label: `${move} · turning the top`, text: pick(lvl,
      'The top layer is your parking space. Turning it moves a white edge above the spot it needs to go down into, without breaking anything on the bottom.',
      'U positions an edge above its target before inserting it with a double turn or a side move.') }
  } else if (move.endsWith('2') && i > 0) {
    note = { label: `${move} · half turn`, text: pick(lvl,
      `A half turn of ${sideName(move[0]!, o)} carries a white edge straight from the top to the bottom (or back) without flipping it.`,
      `${move} moves an edge between U and D keeping its orientation; it's the cleanest way to insert a correctly-oriented edge.`) }
  }
  return { key: `cross${i}`, stage: 'White cross', why, move: note, more: lvl === 'cfop' ? step.learn_more : undefined }
}

function f2lContext(lvl: Level, step: SolutionStep, i: number, pairNo: number, o: Orientation | null | undefined): MoveContext {
  const slot = SLOT_NAMES[step.slot ?? ''] ?? 'empty'
  const why = pick(lvl,
    `Now you fill the four gaps around the cross, one at a time. Each gap takes a corner and an edge: find both in the top layer, join them, then drop them in together. This pair goes into the ${slot} gap.`,
    `F2L pair ${pairNo} into the ${slot} slot. Set up with U moves so the corner and edge can pair, join them, then insert. Every side move is undone later in the same step, so the cross and earlier pairs survive.`)

  // which side faces are "open" (turned away from home) just before move i
  const net: Record<string, number> = {}
  for (let k = 0; k < i; k++) {
    const f = step.moves[k]![0]!
    if (f !== 'U') net[f] = ((net[f] ?? 0) + quarters(step.moves[k]!)) % 4
  }
  const openBefore = Object.values(net).some(q => q)
  const move = step.moves[i] ?? ''
  const face = move[0] ?? ''
  let note: MoveContext['move']
  const pat = patternAt(step.moves, i)
  if (face === 'U') {
    if (!openBefore && i === 0) {
      note = { label: `${move} · setting up`, text: pick(lvl,
        'Turning the top first moves the corner and edge into a good starting position. The top layer is free space: turning it never breaks your cross or the gaps you\'ve already filled.',
        'Setup move: put the pair in a position you can insert from (often hiding it, or making a pair). U is free; it never disturbs solved F2L.') }
    } else if (openBefore) {
      note = { label: `${move} · while the gap is open`, text: pick(lvl,
        'One of the sides is lifted up right now, so turning the top carries a piece into, or out of, the lifted gap. Next, the side goes back down.',
        'With a slot lifted, U moves the piece relative to it: either joining corner and edge or bringing the pair over the slot.') }
    } else {
      note = { label: `${move} · lining up`, text: pick(lvl,
        'Lines the pieces up before the next lift, so they\'re in exactly the right spot to drop in.',
        'Re-aligns the pair over its slot before the insert.') }
    }
  } else if (face) {
    const after = ((net[face] ?? 0) + quarters(move)) % 4
    if (!net[face] && after) {
      note = { label: `${move} · lifting ${sideName(face, o)}`, text: pick(lvl,
        `This lifts ${sideName(face, o)} so its bottom corner and edge rise into the top layer, where you can move them around safely. It will be turned back soon.`,
        `Opens the slot (${move}). It will be closed with the inverse, which keeps the cross intact.`) }
    } else if (net[face] && !after) {
      note = { label: `${move} · putting ${sideName(face, o)} back`, text: pick(lvl,
        `Turns ${sideName(face, o)} back to where it started. Your cross is whole again, and the pair that was waiting on top has dropped into its gap.`,
        'Closes the slot: the inverse of the opening move restores the cross, and the pair goes in with it.') }
    }
  }
  if (!note && pat) note = { label: pat.p.label, text: pick(lvl, pat.p.beginner, pat.p.cfop) }
  return { key: `f2l${pairNo}-${i}`, stage: `Pair ${pairNo} of 4`, why, move: note, more: lvl === 'cfop' ? step.learn_more : undefined }
}

/** Last-layer steps: OLL / PLL (and the 2-look halves of each). */
function lastLayerContext(lvl: Level, step: SolutionStep, i: number): MoveContext {
  const caseName = step.case || ''
  const ph = step.phase
  const lower = caseName.toLowerCase()
  let stage: string, why: string
  if (ph === 'oll') {
    if (lower.startsWith('edge oll')) {
      stage = 'Yellow cross'
      why = pick(lvl,
        'The bottom two layers are done. Now make a yellow plus sign on top (ignore the corners for now). You can\'t do this by turning one side, so you use a recipe: a fixed set of moves that changes only the top and leaves everything else as it was.',
        `Edge orientation (2-look OLL): make the yellow cross on top. Case: ${caseName.replace(/^Edge OLL:\s*/i, '')}.`)
    } else if (lvl === 'beginner' || /^OLL \d+/.test(caseName) && step.title.toLowerCase().includes('corner')) {
      stage = 'Yellow top'
      why = pick(lvl,
        'Now make the whole top yellow by twisting the corners. It\'s another recipe: follow it exactly and the bottom two layers come back untouched, with more yellow on top.',
        `Corner orientation: finish the yellow face. Case: ${caseName}.`)
    } else {
      stage = 'Yellow top (OLL)'
      why = `One-look OLL: spot the case from the yellow pattern on top and on the sides, then apply its algorithm. There are 57 cases. This one is ${caseName}.`
    }
  } else {
    if (lower.startsWith('corner pll')) {
      stage = 'Top corners'
      why = pick(lvl,
        'The top is yellow, but the corners aren\'t in their spots yet. Look for "headlights": two corners on one side whose side colours match. Keep them at the back and the recipe swaps the others into place.',
        `Corner permutation (2-look PLL). Case: ${caseName.replace(/^Corner PLL:\s*/i, '')}. Recognise it by the headlights.`)
    } else if (lvl === 'beginner' || /perm$/i.test(caseName) && step.title.toLowerCase().includes('edge')) {
      stage = 'Top edges'
      why = pick(lvl,
        'Last step! The corners are in place, so this recipe moves the top edges around until every side matches. Then you\'re done.',
        `Edge permutation (2-look PLL): ${caseName}. Spot it by the solved bar or the opposite or adjacent colour swaps.`)
    } else {
      stage = 'Final layer (PLL)'
      why = `One-look PLL: move every last-layer piece into place with one algorithm. This is ${caseName}. Recognise it from the headlights and blocks on the four sides.`
    }
  }

  // AUF prefix: the alg is "<U setup> + <case algorithm>"; the explanation ends with the latter
  const core = (step.explanation ?? '').split(': ').pop()?.trim().split(/\s+/) ?? []
  const auf = core.length && step.moves.length > core.length
    && core.every((m, k) => step.moves[step.moves.length - core.length + k] === m)
    ? step.moves.length - core.length : 0
  const move = step.moves[i] ?? ''
  let note: MoveContext['move']
  if (i < auf) {
    note = { label: `${move} · lining up the top`, text: pick(lvl,
      'This turns the top so the pattern sits exactly where the recipe expects it. A recipe only works from its starting position, so this step comes first.',
      `AUF (${move}): put the case into its recognition angle before running the algorithm.`) }
  } else {
    const coreMoves = step.moves.slice(auf)
    const pat = patternAt(coreMoves, i - auf)
    if (pat) note = { label: pat.p.label, text: pick(lvl, pat.p.beginner, pat.p.cfop) }
    else if (i === auf) {
      note = { label: lvl === 'beginner' ? 'Starting the recipe' : 'The algorithm', text: pick(lvl,
        `From here on it's the recipe${caseName ? ` (${caseName})` : ''}. You don't need to understand each move. The whole sequence only moves top-layer pieces and puts the rest back the way it was.`,
        `${caseName}: ${coreMoves.join(' ')}. Learn it as finger tricks rather than move by move.`) }
    }
  }
  return { key: `${ph}${step.title}-${i}`, stage, why, move: note, more: lvl === 'cfop' ? step.learn_more : undefined }
}

// ---------------------------------------------------------------- entry point
export function explainMove(snap: {
  phase?: string, step_index?: number, move_index?: number,
  settings?: { level?: string }, orientation?: Orientation | null,
  solution?: { steps?: SolutionStep[] } | null
} | null | undefined): MoveContext | null {
  if (!snap || snap.phase !== 'solving') return null
  const steps = snap.solution?.steps
  const si = snap.step_index ?? -1
  const step = steps?.[si]
  if (!steps || !step) return null
  const lvl: Level = snap.settings?.level === 'full' ? 'cfop' : 'beginner'
  const before = steps.slice(0, si).reduce((n, s) => n + s.moves.length, 0)
  const i = Math.max(0, Math.min(step.moves.length - 1, (snap.move_index ?? 0) - before))
  const o = snap.orientation
  switch (step.phase) {
    case 'cross': return crossContext(lvl, step, i, o)
    case 'f2l': {
      // the solver's own pair number (a pair that is already solved has no step of its own)
      const n = Number(/pair (\d)/i.exec(step.title)?.[1]) || steps.slice(0, si + 1).filter(s => s.phase === 'f2l').length
      return f2lContext(lvl, step, i, n, o)
    }
    case 'oll': case 'pll': return lastLayerContext(lvl, step, i)
    case 'auf': return {
      key: 'auf', stage: 'Last turn',
      why: pick(lvl, 'Every piece is where it belongs; one turn of the top lines it up with the rest. Nearly there!',
        'Final AUF: align the last layer. Done!'),
    }
    default: return null
  }
}
