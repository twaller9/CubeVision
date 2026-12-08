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
  voice?: { state?: VoiceState, stt?: boolean, tts?: boolean, llm?: boolean }
  caption?: string
  /** Start was pressed on the phone or on a web page (shared between them) */
  started?: boolean
  orientation?: { top: string, front: string, bottom: string, right: string, rotation_from_scan: string } | null
  steps?: Step[]
  step_index?: number
  move_index?: number
  total_moves?: number
  next?: NextMove | null
  breakdown?: Breakdown | null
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
  | { type: 'reset' }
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

export interface ViewerMessage {
  events?: ServerEvent[]
  snapshot?: Snapshot
  conversation?: Utterance[]
}

export type SimAction = 'live_scan' | 'next_move' | 'wrong_move' | 'drop' | 'rescan'
export type ClientMessage =
  | { type: 'settings' } & Partial<Settings>
  | { type: 'speech_started' | 'speech_ended', id: string | number }
  | { type: 'command', action: 'next' | 'back' | 'repeat' | 'rescan' | 'reset' }
  | { type: 'say', text: string }
  | { type: 'start' | 'stop' }
  | { type: 'reset' }
