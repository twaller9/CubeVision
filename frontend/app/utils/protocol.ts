// Types for the CubeVision wire protocol v2 (see /PROTOCOL.md). Viewer side only.

export type Phase = 'scanning' | 'solving' | 'solved'
export type StepPhase = 'cross' | 'f2l' | 'oll' | 'pll' | 'auf'
export type VoiceState = 'idle' | 'hearing' | 'thinking' | 'speaking'

export interface Settings {
  voice_output: 'web' | 'glasses'
  mic_source: 'glasses' | 'web'
  level: '2look' | 'full'
  /** off = muted: the coach talks one-way and nothing the user says is listened to */
  mic: 'on' | 'off'
  /** which provider to prefer for each voice model (the server falls back to the other) */
  stt: ModelSide
  tts: ModelSide
  llm: ModelSide
}

export type ModelSide = 'local' | 'cloud'
export type ModelKind = 'stt' | 'tts' | 'llm'

export interface ProviderSide {
  /** this side works right now */
  ok: boolean
  /** display name, e.g. "Parakeet-TDT 0.6B v2". Empty when the side is not set up at all. */
  model: string
  /** short reason when ok is false, e.g. "unreachable" or "not configured" */
  note?: string
  /** false = not set up at all on the server (no URL / no key): the choice is disabled */
  configured?: boolean
}

export interface ProviderStatus {
  want: ModelSide
  /** what is actually used now; null = nothing available */
  using: ModelSide | null
  local: ProviderSide
  cloud: ProviderSide
}

export type Providers = Partial<Record<ModelKind, ProviderStatus>>

/** Where the local models (our own GPU machine's gateway) are reached. Absent on older servers. */
export interface LocalModels {
  /** address in use */
  url: string
  /** the built-in default address */
  default: string
  /** a key for the gateway is set on the server; false = the address cannot be used at all */
  configured: boolean
  /** the gateway answered */
  ok: boolean
  /** short reason when ok is false, e.g. "unreachable" or "wrong key" */
  note?: string
  /** optional: the server is still checking a new address (not in the contract; honoured if sent) */
  checking?: boolean
}

/** GET /api/auth (no token needed) */
export interface AuthStatus {
  /** the server has an access token configured */
  required: boolean
  /** the token sent with this request is valid (always true when not required) */
  ok: boolean
}

export interface Step {
  index: number
  phase: StepPhase
  title: string
  moves: string[]
  status: 'done' | 'current' | 'todo'
}

export interface NextMove { move: string, say: string, kind: 'plan' | 'undo' }

export interface Breakdown {
  total_seconds: number
  total_moves: number
  mistakes: number
  rescans: number
  questions: number
  phases: { phase: StepPhase | string, title: string, seconds: number, moves: number }[]
  summary: string
  tip: string
}

export interface Snapshot {
  phase: Phase
  display_state: string
  faces_seen?: string[]
  missing?: string[]
  stickers_known?: number
  settings?: Partial<Settings>
  clients?: { device?: boolean, camera?: boolean, device_mic?: boolean, viewers?: number }
  voice?: { state?: VoiceState, stt?: boolean, tts?: boolean, llm?: boolean, providers?: Providers, local?: LocalModels }
  caption?: string
  /** Start was pressed on the phone or on a web page (shared between them) */
  started?: boolean
  /** the full demo is running (or has finished) on a virtual cube; the camera is ignored */
  demo?: boolean
  orientation?: { top: string, front: string, bottom: string, right: string, rotation_from_scan: string } | null
  steps?: Step[]
  step_index?: number
  move_index?: number
  total_moves?: number
  next?: NextMove | null
  breakdown?: Breakdown | null
  /** camera frame pipeline rates (GET /api/<session>/stats has the same) */
  frames?: { processed_fps?: number, received_fps?: number, processed_total?: number }
  /** the "Live vision" panel (backend/cubevision/vision_view.py) */
  vision?: {
    last?: VisionFrame | null
    /** while scanning: per side (centre colour), how sure each sticker's reading is */
    certainty?: Record<string, { views: number, cells: [string, number][] }> | null
  }
}

export interface VisionFrame {
  t: number
  sides: string[]
  stickers: number
  least_sure: { side: string | null, row: number, col: number, colour: string, p: number, alt: string | null, alt_p: number | null } | null
  screen_rejected: boolean
}

export interface Utterance {
  id: number
  role: 'user' | 'agent'
  text: string
  ts: number
  kind?: string
}

export type ServerEvent =
  | { type: 'welcome' }
  | { type: 'settings', settings: Partial<Settings> }
  /** demo = the full demo starts over on a fresh virtual cube: stay on the solving screen */
  | { type: 'reset', demo?: boolean }
  | { type: 'start' }
  | { type: 'stop' }
  | { type: 'scan_progress', faces_seen: string[], missing: string[], stickers_known: number }
  | { type: 'scan_error', errors: unknown, ambiguous: unknown }
  | { type: 'solution', orientation: NonNullable<Snapshot['orientation']>, steps: Step[], total_moves: number }
  | { type: 'step', index: number, of: number, phase: StepPhase, title: string }
  | { type: 'move', move: string, say: string, kind: 'plan' | 'undo', move_index: number }
  | { type: 'progress', move_index: number, moves_done: string[] }
  | { type: 'off_track', detected_moves: string[], undo: string[] }
  | { type: 'step_done', index: number, phase: StepPhase, title: string, label: string, stickers: number[] }
  | { type: 'lost', reason: string }
  | { type: 'solved', breakdown: Breakdown }
  | { type: 'speech', id: string | number, text: string, kind: string, interrupt: boolean, audio_b64?: string, audio_format?: string, utterance?: Utterance }
  | { type: 'stop_audio', reason: string }
  | { type: 'voice', state: VoiceState }
  | { type: 'transcript', role: 'user', text: string, final: boolean, utterance?: Utterance }
  | { type: 'conversation_cleared' }
  /** something the client asked for was not accepted (e.g. a bad local models address) */
  | { type: 'warning', message: string }

export interface ViewerMessage {
  events?: ServerEvent[]
  snapshot?: Snapshot
  conversation?: Utterance[]
}

export type SimAction = 'demo' | 'live_scan' | 'next_move' | 'wrong_move' | 'drop' | 'rescan'
export type ClientMessage =
  | { type: 'settings' } & Partial<Settings>
  | { type: 'speech_started' | 'speech_ended', id: string | number }
  | { type: 'command', action: 'next' | 'back' | 'repeat' | 'rescan' | 'reset' }
  | { type: 'say', text: string }
  | { type: 'start' | 'stop' }
  | { type: 'reset' }
  /** change the local models address for everyone; '' = back to the default */
  | { type: 'local', url: string }
